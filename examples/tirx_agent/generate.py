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
import re
import sys
import time

from .compaction import (COMPACTION_REASONING, OBSERVATION_TOKENS, PROMPT_NUMBERS, REATTACH_MODES, REATTACH_TOKENS,
                         STATE_RECORDS, SUMMARY_REFERENCES, Checkpoint, prompt_version)
from .finding_feedback import finding_feedback_setting
from .core import (CUT_TURN_CLOSES, GENERATED_STATED, OBSERVATION_ELISIONS, THINK_CLOSES, ContextOverflow, budget_instructions,
                   budget_prompt, episode_messages, evaluate_messages, next_step_setting, run_episode, shown_progress, tool_result,
                   turn_cap_instructions)
from .credit import resolve as resolve_credit
from .performance_reward import apply_reward_formula, resolve_reward, reward_terms, withhold_unjudged
from . import episode_clock, inference_records, kernel_stub, start_kernel, start_steps
from .rollout_progress import track as track_rollout_progress
from .episode_clock import EpisodeClock, WaitCapExceeded
from . import gpu_run, run_tool
from .start_grade import configure as configure_start_grade, counts_as_correct, reward_reference, shown_reference
from .environment import (SandboxInfrastructureError, SandboxTracker, candidate_driven, make_environment,
                          open_sandbox, sandbox_runtime)
from .task_registry import (COMMAND_SECONDS, SANDBOX_MEMORY, get_task, knowledge_base, require_runnable, row_shape, sandbox_shape,
                            task_ids, task_prompt)
from .training import UngradedEpisode, excluded_episode, exclusion_causes, export_episode

BASE = Path(__file__).resolve().parents[2] / 'setup/tirx-b200'
# The RL dataset identities: each active registry task's default (timed) shape.
TASK_IDS = task_ids()


def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, indent=2))
    temporary.replace(path)


# Compaction limits an RL config may set, each Checkpoint's default when absent (compaction.py):
# "trigger_fraction" (the share of the context from which an exchange compacts, 0.8),
# "summary_tokens" (the summary generation cap, 2048), "tail_tokens" (the earlier exchanges the
# resumed context keeps verbatim, 1536) and "last_exchange_tokens" (the bound of the verbatim last
# exchange under compaction_tail_bound, 4096) and "tail_exchanges" (how many recent exchanges the kept
# tail may hold, 4). A longer context may want larger ones.
COMPACTION_LIMITS = ('trigger_fraction', 'summary_tokens', 'tail_tokens', 'last_exchange_tokens', 'tail_exchanges')


def compaction_limits(config):
    """The Checkpoint keyword arguments for the compaction limits the config sets; empty when it sets
    none, so a config without them builds the Checkpoint it built before."""
    limits = {key: config[key] for key in COMPACTION_LIMITS if key in config}
    for key, value in limits.items():
        lowest = 0 if key == 'tail_tokens' else 1
        if key == 'trigger_fraction':
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not 0 < value < 1:
                raise ValueError('trigger_fraction must be a number between 0 and 1')
        elif isinstance(value, bool) or not isinstance(value, int) or value < lowest:
            raise ValueError(f'{key} must be an integer of at least {lowest}')
    if limits and not config['compaction']:
        raise ValueError(f'{", ".join(limits)} requires compaction')
    return limits


# The numbers the summary request names (compaction.PROMPT_NUMBERS: "summary_target_tokens",
# "summary_verified_names", "summary_read_facts_limit", "summary_reference_paths", "summary_fact_lines"),
# each a positive integer the selected request must name; absent, the request names the number it
# always has. "summary_think_tokens" (summary_thinking only; compaction.THINK_TOKENS, 1024, when
# absent) bounds the summary call's thinking.
def summary_options(config, thinking):
    """The Checkpoint keyword arguments for the summary request numbers and thinking budget the config
    sets; empty when it sets none."""
    options = {}
    numbers = {key: config[key] for key in PROMPT_NUMBERS if key in config}
    if numbers:
        options['prompt_numbers'] = numbers
    if 'summary_think_tokens' in config:
        value = config['summary_think_tokens']
        if isinstance(value, bool) or not isinstance(value, int) or value < 1:
            raise ValueError('summary_think_tokens must be a positive integer')
        if not thinking:
            raise ValueError('summary_think_tokens requires summary_thinking')
        options['think_tokens'] = value
    if options and not config['compaction']:
        raise ValueError(f'{", ".join(key for key in (*PROMPT_NUMBERS, "summary_think_tokens") if key in config)} '
                         'requires compaction')
    return options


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


# SGLang's own input limit sits below its context length: the scheduler accepts an input shorter than
# max_req_input_len = context_len - 1 - 5 tokens and clamps max_new_tokens to context_len - 2 - input
# without saying so (sglang 0.5.20: tp_worker.get_worker_info, managers/utils.validate_input_length,
# scheduler max_new_tokens clamp). An episode window of context_tokens - 6 keeps every request's input
# and max_new_tokens inside both. Speculative decoding (MTP) reserves more and is not supported here.
SGLANG_RESERVED_TOKENS = 6
# The texts of SGLang's 400 for an input over its limit (validate_input_length and
# TokenizerManager._validate_one_request).
CONTEXT_REJECTIONS = ('exceeds the maximum allowed length', "longer than the model's context length",
                      "exceeds the model's maximum context length")


class InferenceRejected(Exception):
    """The inference server rejected a /generate request (a 4xx other than a too-long input): our
    request, not the model's doing, so the episode is excluded, never graded."""


def server_context(args):
    """SGLang's context length: --sglang-context-length, else the checkpoint's max_position_embeddings
    (top level or text_config, as SGLang derives it); None when neither is known."""
    if getattr(args, 'sglang_context_length', None):
        return args.sglang_context_length
    try:
        config = json.loads((Path(args.hf_checkpoint) / 'config.json').read_text())
    except (AttributeError, TypeError, OSError, ValueError):
        return None
    for section in (config, config.get('text_config') or {}):
        if isinstance(section.get('max_position_embeddings'), int):
            return section['max_position_embeddings']
    return None


def request_window(args, context):
    """The episode window every inference request fits: the configured context, cut to SGLang's
    context less SGLANG_RESERVED_TOKENS where that binds (a context below the server's is unchanged);
    with the server's context unknown, context less SGLANG_RESERVED_TOKENS."""
    server = server_context(args) or context
    return min(context, server - SGLANG_RESERVED_TOKENS)


async def send_generate(post, url, request, window, headers=None):
    """POST one /generate request whose input and max_new_tokens fit window, without retrying a
    rejection. ContextOverflow: the request does not fit (refused unsent) or SGLang rejected its input as
    too long; InferenceRejected: SGLang rejected it otherwise. Other failures propagate as before."""
    import httpx

    needed = len(request['input_ids']) + request['sampling_params']['max_new_tokens']
    if request['sampling_params']['max_new_tokens'] < 1 or needed > window:
        raise ContextOverflow(f"Request of {len(request['input_ids'])} input and "
                              f"{request['sampling_params']['max_new_tokens']} new tokens does not fit "
                              f"the {window}-token window")
    try:
        return await post(url, request, headers=headers, retry_rejections=False)
    except httpx.HTTPStatusError as error:
        text = error.response.text[:1000]
        if error.response.status_code == 400 and any(phrase in text for phrase in CONTEXT_REJECTIONS):
            raise ContextOverflow(f'SGLang rejected the input as too long: {text}') from error
        if 400 <= error.response.status_code < 500 and error.response.status_code not in (408, 429):
            raise InferenceRejected(f'SGLang rejected the request ({error.response.status_code}): {text}') from error
        raise


def mark_interrupted(sample, error):
    """Mark a sample whose episode an exception or a cancellation ended before generate returned it
    (error: what ended it; None when generate returned). Such a sample never reaches training: the
    exception reaches slime, and the fully-async worker drops a cancelled task's result and stops on
    a failed one. Its trace (episode.json) would otherwise read as a completed episode without a
    reward; it says so instead, with slime's ABORTED status for a sample that was not finished."""
    if error is None:
        return
    reason = 'cancelled' if isinstance(error, asyncio.CancelledError) else 'error'
    sample.metadata['tirx_interrupted'] = {'reason': reason, 'error': f'{type(error).__name__}: {error}'[:2000]}
    sample.status = sample.Status.ABORTED


ONE_CALL = 'Tools (one call per turn; you may reason before calling)'
SEVERAL_CALLS = ('Tools (up to {count} calls per turn, run in order; calls after evaluate or submit do not run; '
                 'you may reason before calling)')


def parallel_tool_calls(config):
    """The parallel_tool_calls of an RL config: a count from 2 to 8, or None (one call per turn)."""
    count = config.get('parallel_tool_calls')
    if count is not None and (not isinstance(count, int) or isinstance(count, bool) or not 2 <= count <= 8):
        raise ValueError('parallel_tool_calls must be an integer from 2 to 8')
    return count


def parallel_instructions(instructions, count):
    """The instructions with the tool line stating how many calls a turn may make."""
    if instructions.count(ONE_CALL) != 1:
        raise ValueError('The instructions lack the one-call tool line that parallel_tool_calls restates')
    return instructions.replace(ONE_CALL, SEVERAL_CALLS.format(count=count))


def one_gate_run_setting(config):
    """"one_cpu_gate_run" (default false; an experiment): the CPU gate runs once with the CPUs and the time limit of the
    retry, instead of a first run that a check over the budget loses (checked_evaluator.ESCALATION_CPUS). It leaves
    no retry for "gpu_before_cpu_retry" to come before, so a run has one of the two."""
    one = config.get('one_cpu_gate_run', False)
    if not isinstance(one, bool):
        raise ValueError('one_cpu_gate_run must be true or false')
    if one and config.get('gpu_before_cpu_retry', False):
        raise ValueError('one_cpu_gate_run and gpu_before_cpu_retry exclude each other')
    return one


def long_check_setting(config):
    """"long_check_from_probe" (default false): evaluate checks bytes whose check in a command of this episode seems to have
    taken longer than the gate's budget once, with the retry's CPUs and time limit (checked_evaluator.long_check; with
    "check_reuse" also bytes whose kept steps together took longer, start_steps.kept_seconds). It needs commands that may
    run longer than the budget ("sandbox_command_seconds")."""
    from .checked_evaluator import CPU_GATE_SECONDS
    known = config.get('long_check_from_probe', False)
    if not isinstance(known, bool):
        raise ValueError('long_check_from_probe must be true or false')
    if known and config.get('gpu_before_cpu_retry', False):
        raise ValueError('long_check_from_probe and gpu_before_cpu_retry exclude each other')
    if known and sandbox_limits(config)[0] <= CPU_GATE_SECONDS:
        raise ValueError(f'long_check_from_probe needs sandbox_command_seconds above {CPU_GATE_SECONDS}: no shorter '
                         "command can show a check over the gate's budget")
    return known


def episode_step_seconds(config, deferred_remeasure):
    """The real seconds the episode's tool sandbox must outlive: the episode's real-time cap
    (episode_clock "model": episode_wait_cap x episode_seconds; else episode_seconds), the deferred
    re-measure's horizon, and one last evaluation after the cap: its proven retries' allowance
    (kcoral_evaluator.PROVEN_RETRY_SECONDS) and its CPU gate with its restart and the repeat
    of a restart that crashed (checked_evaluator). The sandbox's Slurm step outlives it
    (enroot_environment.step_minutes); a step killed at its limit would exclude a graded episode."""
    from .kcoral_evaluator import PROVEN_RETRY_SECONDS
    from .checked_evaluator import CPU_GATE_SECONDS, ESCALATION_SECONDS
    seconds = config['episode_seconds']
    if config.get('episode_clock', 'wall') == 'model':
        seconds *= config.get('episode_wait_cap', episode_clock.DEFAULT_CAP_FACTOR)
    if deferred_remeasure is not None:
        seconds += deferred_remeasure['horizon_seconds']
    return seconds + PROVEN_RETRY_SECONDS + CPU_GATE_SECONDS + 2 * ESCALATION_SECONDS


SANDBOX_MEMORY_SIZE = re.compile(r'[1-9][0-9]*[mg]')


def sandbox_limits(config):
    """(per-command seconds, memory) of the episode's tool sandbox, where the model's own commands run:
    "sandbox_command_seconds", a positive integer (absent: COMMAND_SECONDS), and "sandbox_memory", a size
    such as "32g" (absent: SANDBOX_MEMORY)."""
    seconds = config.get('sandbox_command_seconds', COMMAND_SECONDS)
    if isinstance(seconds, bool) or not isinstance(seconds, int) or seconds < 1:
        raise ValueError('sandbox_command_seconds must be a positive integer')
    memory = config.get('sandbox_memory', SANDBOX_MEMORY)
    if not isinstance(memory, str) or not SANDBOX_MEMORY_SIZE.fullmatch(memory):
        raise ValueError('sandbox_memory must be a size such as "32g"')
    return seconds, memory


def continuation_ids(options, tokenizer):
    """The token IDs of a continuation observation: format_observation of one result; of several,
    format_observations within the observation cap, as core.run_episode shows a turn of several calls
    (core.fit_observations)."""
    from .core import fit_observations

    def ids(observation):
        if isinstance(observation, list):
            return fit_observations(observation, tokenizer, options['format_observations'],
                                    options['max_observation_tokens'])[0]
        return tokenizer.encode(options['format_observation'](observation), add_special_tokens=False)
    return ids


def continuation_observation(result, turns, context_left, length, generated_left=None, turn_tokens=None,
                             version='v11'):
    """The observation that continues the episode after its first passing evaluate: exactly what
    that evaluate returns (its tool_result) with the usual episode_progress, so the model sees one
    seamless episode. turns is what the episode's turn budget has left; the context left is counted after
    the observation itself (`length(observation)` tokens), as core.run_episode counts it.
    generated_left (episode_messages v11, v12) also reports the generated tokens left; turn_tokens
    (turn_cap_note) the per-turn generation cap, as core.run_episode reports it. version is
    episode_messages."""
    progress = {'turns_remaining': turns, 'context_tokens_remaining': context_left}
    if turn_tokens is not None:
        progress['tokens_per_turn'] = turn_tokens
    if generated_left is not None:
        progress['generated_tokens_remaining'] = generated_left

    def framed():
        shown = shown_progress(progress, version)
        if isinstance(result, list):
            # A first-correct turn of several calls (parallel_tool_calls): one response per call, the
            # progress on the first, as core.run_episode frames such a turn.
            return [{'episode_progress': shown, 'tool_result': result[0]}, *({'tool_result': item} for item in result[1:])]
        return {'episode_progress': shown, 'tool_result': result}
    for _ in range(3):
        left = max(0, context_left - length(framed()))
        if left == progress['context_tokens_remaining']:
            break
        progress['context_tokens_remaining'] = left
    return framed()


@track_rollout_progress  # reports each finished training episode (rollout_progress.py); changes nothing in it
async def generate(args, sample, sampling_params, evaluation=False):
    from slime.rollout.sglang_rollout import GenerateState
    from slime.utils.http_utils import post
    from .checked_evaluator import CheckedEvaluator, long_check
    from .explore_b200 import assistant_turn_end, observation_formatter, observations_formatter
    from .inference import TOOLS
    from . import edit_tool as edit
    from .kcoral_evaluator import (BUSY_RETRIES, JUDGE_DISCONNECTED, EvaluationInfrastructureError, JudgeWindow,
                                   judge_retry, judge_wait_seconds, retry_pause)
    from .async_steps import allows_policy_crossing

    if any(getattr(args, flag, False) for flag in
           ('partial_rollout', 'group_rm', 'use_rollout_routing_replay', 'use_score_centering')):
        raise ValueError('Initial TIRx integration does not support partial rollout, group RM, R3 or score centering')
    validate_sampling(sampling_params)
    # An exception a caller is handling around this call is not this episode's (mark_interrupted).
    handled_outside = sys.exc_info()[1]
    started = time.monotonic()
    config = json.loads(Path(os.environ['TIRX_RL_CONFIG']).read_text())
    # Past episode_seconds of wall time from here, the episode ends before its next turn as the turn
    # limit ends it ('wall_clock'): the final evaluation grades it; it is never excluded.
    # "episode_clock": "model" counts the episode's time without its waits for shared infrastructure
    # (episode_clock.py: judge slots, kcoral's queue, busy judges, sandbox CPUs), with a hard cap of
    # episode_wait_cap (default 2) times episode_seconds of real time, which ends the episode as the
    # wall clock does (termination 'wait_cap': graded; excluded only without any candidate); absent
    # or "wall" counts all wall time.
    clock_mode = config.get('episode_clock', 'wall')
    if clock_mode not in ('wall', 'model'):
        raise ValueError('episode_clock must be "wall" or "model"')
    if clock_mode == 'model':
        clock = EpisodeClock(config['episode_seconds'], config['episode_seconds']
                             * config.get('episode_wait_cap', episode_clock.DEFAULT_CAP_FACTOR))
        deadline = clock
        clock_token = episode_clock.CLOCK.set(clock)
    else:
        clock = clock_token = None
        deadline = started + config['episode_seconds']
    config['judge_url'] = os.environ.get('TIRX_KCORAL_URL', config['judge_url'])
    runtime = json.loads(Path(os.environ.get('TIRX_TASK_RUNTIME', BASE / 'runtime.json')).read_text())
    if runtime['runtime_id'] != config['runtime_id']:
        raise ValueError('Task runtime changed since the RL configuration was pinned')
    # Credit assignment inside the episode (credit.py); 'episode' unless the config says otherwise.
    credit = resolve_credit(config.get('credit_mode', 'episode'), config.get('credit_options'))
    # The terminal reward formula (performance_reward.resolve_reward); gate_log unless the config names
    # the legacy log1p. Credit modes read a correct kernel as a positive reward, which gate_log does not keep.
    reward_options = resolve_reward(config.get('reward_formula', 'gate_log'), config.get('reward_options'))
    if reward_options is not None and credit[0] != 'episode':
        raise ValueError('reward_formula gate_log requires credit_mode episode')
    context = args.rollout_max_context_len
    if not context or context != config['context_tokens']:
        raise ValueError('Trainer/rollout context must match the pinned configuration')
    # The window the loop counts against: every request, its input and max_new_tokens, fits SGLang.
    # The prompt still states context_tokens.
    window = request_window(args, context)
    task = sample.metadata['task']
    # A row of a non-default shape (GEMM 1024) names it; the default shape's rows do not.
    shape = row_shape(sample.metadata)
    if sample.metadata['task_id'] != require_runnable(task, shape).task_id:
        raise ValueError('Dataset task and evaluator identity disagree')
    # A start-kernel variant's row (start_kernel.py) names the variant: the base task's episode with the
    # variant's prompt and its correct kernel written to /workspace/kernel.py before the first turn.
    start = start_kernel.for_row(sample.metadata)
    if start is not None:
        start_kernel.require_timed(start)
        expected_prompt = start_kernel.prompt(start.id, config['episode_turns'], context)
        if kernel_stub.enabled(config) is not None:
            raise ValueError('A start-kernel variant cannot also seed the kernel stub')
    else:
        expected_prompt = task_prompt(task, shape, config['episode_turns'], context)
    # "episode_messages": "v11" also states the generated-token budget in the instructions and the
    # prompt's budget line (core.budget_instructions, core.budget_prompt), reports it in every
    # episode_progress and names the limit that stopped a command; "v12" words the same with the generated tokens
    # first and what is left of each budget as one number (core.shown_progress). Absent or "v10" keeps v10's.
    limits = episode_messages(config)
    if limits in GENERATED_STATED:
        stated = budget_prompt(expected_prompt, config['episode_turns'], context, config['episode_generated_tokens'],
                               limits)
        # The dataset row is the v10 prompt; a sample generated again already shows the stated one.
        if sample.prompt == expected_prompt:
            sample.prompt = stated
        expected_prompt = stated
    # "seed_kernel_stub": true starts the episode with /workspace/kernel.py holding only the task's
    # entry interface and an empty body (kernel_stub.py) and says so in the prompt in place of
    # "The workspace has no kernel.py."; off by default.
    stub, stated = kernel_stub.prepare(config, task, sample.metadata['task_id'], expected_prompt)
    if stub is not None:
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
    if start is not None:
        sample.metadata['tirx_start_kernel'] = start.record()
        (directory / 'start-kernel.py').write_text(start.source)
    state = GenerateState(args)
    tokenizer = state.tokenizer
    instructions = json.loads((BASE / 'profiles/provider-neutral-coding.json').read_text())['content']
    if not isinstance(instructions, str):
        instructions = '\n'.join(item['text'] for item in instructions)
    if start is not None:
        instructions = start_kernel.instructions(instructions)
    # "edit_tool": true adds the edit_file tool (edit_tool.py) and its instructions; an A/B arm.
    # "workflow_note": true (requires edit_tool) adds edit_tool.WORKFLOW_NOTE after those instructions.
    edit_tool, tools, instructions = edit.configure(config, TOOLS, instructions)
    # "run_kernel": true writes the kernel runner into the workspace and appends run_tool.INSTRUCTIONS;
    # its whole-command GPU runs go to the judge (gpu_run.py), at most "gpu_run_limit" (default 40) per
    # episode. Off by default.
    runner, instructions = run_tool.configure(config, instructions)
    gpu_run_limit = config.get('gpu_run_limit', gpu_run.DEFAULT_LIMIT)
    if isinstance(gpu_run_limit, bool) or not isinstance(gpu_run_limit, int) or gpu_run_limit < 0:
        raise ValueError('gpu_run_limit must be a non-negative integer')
    # "launch_deadline" (default true): a test launch of the judge's measure, the checked launch of a GPU run, and a
    # launch in a script of the model (tool_launcher.LaunchLimit), that the GPU has had unfinished for 10 s ends there
    # (kcoral_evaluator.LAUNCH_DEADLINE_SECONDS, remote_runner.RUN_LAUNCH_DEADLINE_SECONDS) instead of at the 90 s
    # CPU-time limit. False sends no deadline, so the judge measures and runs exactly as before it.
    launch_deadline = config.get('launch_deadline', True)
    if not isinstance(launch_deadline, bool):
        raise ValueError('launch_deadline must be true or false')
    # "quick_exit" (default false): the process of a GPU run or a measure that finished without an error ends at once,
    # without its libraries' teardown, so the GPU is free 0.6 s sooner (run_kernel.quick_exit). Nothing the model sees changes.
    quick_exit = config.get('quick_exit', False)
    if not isinstance(quick_exit, bool):
        raise ValueError('quick_exit must be true or false')
    # "parallel_check" (default false): the judge checks the outputs of an evaluation's test cases beside the GPU's work and
    # not between two launches (staged_measure.ParallelCheck). The verdict and its report are the same.
    parallel_check = config.get('parallel_check', False)
    if not isinstance(parallel_check, bool):
        raise ValueError('parallel_check must be true or false')
    # "helpers_later" (default false): a GPU run's --save-only, --expect and --show are evaluated after the lease also when
    # they use a Python file beside the kernel (run_kernel.helper_definitions). Nothing the model sees changes.
    helpers_later = config.get('helpers_later', False)
    if not isinstance(helpers_later, bool):
        raise ValueError('helpers_later must be true or false')
    one_gate_run = one_gate_run_setting(config)
    long_check_from_probe = long_check_setting(config)
    # "gpu_before_cpu_retry" (default false; an experiment): a kernel whose first CPU gate run reaches its time limit
    # takes the GPU tests before the longer second run, which a failure there makes unnecessary
    # (checked_evaluator._gpu_before_retry). Requires launch_deadline, and evaluate_reuse: a failure there leaves no
    # finished CPU check, so without the reuse the same bytes would take both runs again. A kernel is still correct only after its CPU
    # checks finished clean.
    gpu_before_retry = config.get('gpu_before_cpu_retry', False)
    if not isinstance(gpu_before_retry, bool):
        raise ValueError('gpu_before_cpu_retry must be true or false')
    if gpu_before_retry and config.get('evaluate_reuse') is not True:
        raise ValueError('gpu_before_cpu_retry requires evaluate_reuse')
    # "precompile_python" (default false): "files" or "script" compiles a kcoral_python request's kernels before
    # it takes the GPU lease (gpu_run.PRECOMPILE). Nothing the model sees changes.
    precompile_python = config.get('precompile_python', False)
    if precompile_python is not False and precompile_python not in gpu_run.PRECOMPILE_MODES:
        raise ValueError(f'precompile_python must be false or one of {gpu_run.PRECOMPILE_MODES}')
    if limits in GENERATED_STATED:
        instructions = budget_instructions(instructions, config['episode_turns'], context,
                                           config['episode_generated_tokens'], limits)
    # "parallel_tool_calls": N runs up to N native tool calls of one turn in order, each with its own
    # tool response as the chat template renders several (core.run_episode); evaluate and submit end
    # the turn's calls. Absent, a turn with several calls is rejected as before.
    parallel = parallel_tool_calls(config)
    if parallel:
        instructions = parallel_instructions(instructions, parallel)
    # "turn_cap_note": true states the per-turn generation cap at the end of the Budget paragraph, with
    # generic advice to keep derived facts in a workspace file and build the kernel in steps
    # (core.turn_cap_instructions), and reports it as tokens_per_turn in every episode_progress.
    turn_cap_note = config.get('turn_cap_note', False)
    if not isinstance(turn_cap_note, bool):
        raise ValueError('turn_cap_note must be true or false')
    if turn_cap_note:
        instructions = turn_cap_instructions(instructions, config['turn_generation_tokens'])
    image = runtime['images'][get_task(task).sandbox['image']]
    execution_runtime = sandbox_runtime()
    # "knowledge_base": the knowledge-base options (task_registry.KNOWLEDGE_BASE_OPTIONS) the sandbox
    # documents carry. They are pinned in the executor (executor.json knowledge_base), which must have
    # been promoted with exactly these; absent means none.
    options = knowledge_base(config.get('knowledge_base', []))
    if execution_runtime['backend'] == 'enroot' and tuple(execution_runtime.get('knowledge_base', [])) != options:
        raise ValueError(f"The executor's knowledge-base options {execution_runtime.get('knowledge_base', [])} "
                         f'are not the configuration\'s {list(options)}')
    if runtime.get('image_format') == 'enroot-squashfs' and execution_runtime['backend'] != 'enroot':
        raise ValueError('The selected task runtime requires the Enroot execution backend')
    # "start_kernel_pregraded": true answers an evaluate of the unchanged start kernel from its stored
    # correctness and a timing shared by every run (start_grade.py), which is measured now, in the
    # background, when no stored one fits this setup. Without either, and by default, the kernel is
    # evaluated in the episode. A stored failure of any start kernel stops the run here.
    start_grade, grade_record = configure_start_grade(config, start, image, execution_runtime,
                                                      Path(os.environ['TIRX_RL_OUTPUT']) / 'start-timings',
                                                      group=(evaluation, sample.group_index))
    if grade_record is not None:
        sample.metadata['tirx_start_grade'] = grade_record
        changed = grade_record.get('correctness_changed')
        print(f'{directory.name}: start kernel {start.id}: '
              + (f'no shared grade ({grade_record["reason"]})' if start_grade is None else 'shared grade')
              + (f'; checked before a change of {", ".join(changed)}' if changed else ''), flush=True)
    # "start_kernel_correct" (default true with reward_formula gate_log): the start kernel counts as correct from the
    # beginning, so an episode that verifies no kernel is graded as the unchanged start kernel (reward start_f)
    # and not -1, unless it leaves no kernel.py (performance_reward.start_kernel_score), and is not graded when no
    # kernel beat the start and one got no verdict (performance_reward.unjudged_candidates). Nothing the model sees
    # changes. Recorded, with whether it decided the grade, as metadata tirx_start_correct.
    start_correct = counts_as_correct(config, start, reward_options is not None)
    if start is not None:
        sample.metadata['tirx_start_correct'] = {'enabled': start_correct, 'used': False}
    save(directory / 'manifest.json', {'config':config, 'runtime':runtime, 'image':image,
         'sandbox_runtime': execution_runtime,
         'sampling':sampling_params, 'prompt':sample.prompt, 'instructions':instructions})
    generation = 0
    versions = set()
    # Under in-place weight syncs (the asynchronous run) an episode may continue under the next
    # policy; each token keeps the log-prob of the policy that sampled it. Otherwise it must finish
    # under the one policy it started with.
    crossing = allows_policy_crossing(args) and not evaluation
    # "inference_records": "delta" (the default) stores a request that extends the previous one as
    # its appended input_ids; "full" stores every request's whole input_ids (inference_records.py).
    records = inference_records.RecordWriter(inference_records.mode(config))

    async def infer(ids, remaining):
        nonlocal generation
        generation += 1
        params = {**sampling_params, 'max_new_tokens':min(config['turn_generation_tokens'], remaining), 'top_k':-1}
        headers = ({'X-SMG-Routing-Key':sample.session_id} if sample.session_id
                   and getattr(args, 'router_policy', None) == 'consistent_hashing' else None)
        request = {'input_ids':ids, 'sampling_params':params, 'return_logprob':True}
        path = directory / 'inference' / f'generation-{generation:04d}.json'
        stored = records.stored(generation, request)
        save(path, {'request':stored})
        try:
            output = await send_generate(post, f'http://{args.sglang_router_ip}:{args.sglang_router_port}/generate',
                                         request, window, headers=headers)
        except (ContextOverflow, InferenceRejected) as error:
            save(path, {'request':stored, 'rejected':f'{type(error).__name__}: {error}'})
            raise
        save(path, {'request':stored, 'output':output})
        versions.update(policy_versions(output['meta_info'], allow_crossing=crossing))
        sample.metadata['tirx_policy_versions'] = sorted(versions, key=lambda v: (len(str(v)), str(v)))
        if len(versions) != 1 and not crossing:
            raise ValueError('Initial smoke episode must finish under one frozen policy')
        return output

    checked = CheckedEvaluator(directory / 'evaluations', image, config['judge_url'], size=shape, task=task,
                               execution_runtime=execution_runtime, launch_deadline=launch_deadline, quick_exit=quick_exit,
                               parallel_check=parallel_check, one_gate_run=one_gate_run,
                               known_long=(lambda sha256: long_check((sample.metadata or {}).get('tirx_events'), sha256))
                               if long_check_from_probe else None, gpu_before_retry=gpu_before_retry)

    tracker = SandboxTracker()

    async def evaluate(source, metadata):
        started = time.monotonic()
        # Busy/disconnect retries stop once the judge has had the request this long (JudgeWindow).
        window = JudgeWindow(judge_wait_seconds())
        # waited: seconds the judge has not taken it, asked or paused between two tries, without the slot queue and the
        # CPU gate that a try goes through first.
        retries, disconnects, waited = 0, 0, 0.0
        sandbox_failures = 0
        while True:
            # Each attempt's .service.json/.busy.json records how many busy retries preceded it.
            token = BUSY_RETRIES.set(retries)
            tracker.call = 'evaluate'
            try:
                report = await checked(source, metadata)
            except SandboxInfrastructureError as error:
                # The CPU gate and judge build run in fresh sandboxes of their own: a retry is a
                # fresh sandbox on the same bytes.
                if sandbox_failures >= SANDBOX_RETRIES or candidate_driven(error):
                    raise
                sandbox_failures += 1
                print(f'{directory.name}: evaluation sandbox failed: {error}; retry {sandbox_failures} '
                      f'of {SANDBOX_RETRIES} in a fresh sandbox', flush=True)
            except EvaluationInfrastructureError as error:
                window.spend(error)
                disconnects = disconnects + 1 if str(error) == JUDGE_DISCONNECTED else 0
                pause = retry_pause(error, disconnects)
                if getattr(error, 'submitted_at', None) is not None and judge_retry(error, window.open()):
                    # Refused as busy or dropped unanswered: nothing ran; the attempt and the pause
                    # before the resubmission are the judge's time, not the model's.
                    episode_clock.exclude('judge_busy', time.monotonic() - error.submitted_at + pause)
                if not judge_retry(error, window.open()):
                    if retries:
                        print(f'{directory.name}: evaluation failed after {retries} kcoral busy retries, '
                              f'{time.monotonic() - started:.1f}s: {error}', flush=True)
                    raise
                submitted = getattr(error, 'submitted_at', None)
                waited += time.monotonic() - submitted if submitted is not None else 0
                episode_clock.check_judge_wait(waited, judge_wait_seconds())
                retries += 1
                print(f'{directory.name}: {error}; retry {retries} after '
                      f'{time.monotonic() - started:.1f}s', flush=True)
                await asyncio.sleep(pause)
                waited += pause
            else:
                if retries:
                    print(f'{directory.name}: kcoral accepted after {retries} busy retries, '
                          f'{time.monotonic() - started:.1f}s', flush=True)
                return report
            finally:
                BUSY_RETRIES.reset(token)

    # "compaction_prompt": "v3" selects the v3 summary request and resume message (compaction.py);
    # absent or "v2" keeps v2.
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
    # most summary_think_tokens, 1024 by default) before the note; "fact_ledger" (facts template)
    # checks [ran] tags against the tool history and carries fixed errors and dead ends across
    # compactions (compaction.py, core.py);
    # "environment_facts" (v3 prompt) asks the note for the paths, names and commands learned and, with
    # state_block, adds the workspace paths and missing names the controller observed;
    # "summary_read_facts" (summary_order state_first) keeps facts read in docs or source, with their
    # paths, apart from facts verified by running (compaction.READ_FACTS);
    # "compaction_fit_summary" (with the per-turn cap) moves the trigger early enough that a whole turn,
    # a whole observation and the summary call all fit; "compaction_skip" does not compact an exchange
    # past the trigger when the episode is expected to end in this window (compaction.skip_reason);
    # "compaction_current_progress" (state_record v2) removes the pre-compaction episode_progress from
    # the kept tail's tool results and states the context in use in the record (compaction.strip_progress).
    # Late compactions (compaction.SCALED_SUMMARY_FLOOR): "summary_budget_scale" caps the summary at an
    # eighth of the generated tokens left (at least 512); "resume_next_action" (state_block) tells the
    # resumed turn to continue from the note's next action; "keep_cut_notice" says in the resume
    # message that the last turn was cut at the per-turn cap with nothing run.
    switches = {key: config.get(key, False) for key in
                ('compaction_tail_bound', 'summary_retry', 'state_block', 'cut_turn_note', 'warning_forecast',
                 'summary_thinking', 'fact_ledger', 'environment_facts', 'summary_read_facts',
                 'compaction_fit_summary', 'compaction_skip', 'summary_budget_scale', 'resume_next_action',
                 'keep_cut_notice', 'compaction_current_progress')}
    for key, value in switches.items():
        if not isinstance(value, bool):
            raise ValueError(f'{key} must be true or false')
        if value and key != 'warning_forecast' and not config['compaction']:
            raise ValueError(f'{key} requires compaction')
    # "cut_turn_keep": "tail" (requires compaction; off by default) drops a turn cut at the per-turn cap
    # from the live context but keeps its last "cut_turn_keep_tokens" tokens (default 1024), where the
    # turn ended up, instead of its first 256 (drop_cut_turns) or all of it (the default).
    cut_turn_keep = config.get('cut_turn_keep', 'head')
    if cut_turn_keep not in ('head', 'tail'):
        raise ValueError('cut_turn_keep must be "head" or "tail"')
    if cut_turn_keep == 'tail' and not config['compaction']:
        raise ValueError('cut_turn_keep requires compaction')
    cut_turn_keep_tokens = config.get('cut_turn_keep_tokens', 1024 if cut_turn_keep == 'tail' else 256)
    if isinstance(cut_turn_keep_tokens, bool) or not isinstance(cut_turn_keep_tokens, int) or not (
            0 < cut_turn_keep_tokens < config['turn_generation_tokens']):
        raise ValueError('cut_turn_keep_tokens must be a positive integer below turn_generation_tokens')
    # "reattach": "kernel" | "recent" (with "reattach_tokens", default 6000) restores current workspace
    # files after each compaction that lands (compaction.reattach_block); off when absent.
    reattach = config.get('reattach')
    reattach_tokens = config.get('reattach_tokens', REATTACH_TOKENS)
    if reattach is not None:
        if reattach not in REATTACH_MODES:
            raise ValueError(f'reattach must be one of {list(REATTACH_MODES)}')
        if not isinstance(reattach_tokens, int) or isinstance(reattach_tokens, bool) or reattach_tokens < 1:
            raise ValueError('reattach_tokens must be a positive integer')
        if not config['compaction']:
            raise ValueError('reattach requires compaction')
    # "compaction_reasoning": "empty" (requires compaction) leaves the template's empty thinking where
    # compaction drops a kept turn's reasoning, and says so once in the resume message; absent or
    # "marker" writes REASONING_DROPPED inside the thinking (compaction.bound_exchange).
    compaction_reasoning = config.get('compaction_reasoning', 'marker')
    if compaction_reasoning not in COMPACTION_REASONING:
        raise ValueError(f'compaction_reasoning must be one of {list(COMPACTION_REASONING)}')
    if compaction_reasoning != 'marker' and not config['compaction']:
        raise ValueError('compaction_reasoning requires compaction')
    # "state_record": "v2" (with state_block; "v1" by default) makes the controller record the verified
    # state the note must defer to: kernel.py's hash and whether it changed since its last evaluation,
    # that evaluation's result, the best passing candidate and the episode's tools (compaction.verified_record).
    state_record = config.get('state_record', 'v1')
    if state_record not in STATE_RECORDS:
        raise ValueError(f'state_record must be one of {list(STATE_RECORDS)}')
    if state_record != 'v1' and not switches['state_block']:
        raise ValueError('state_record v2 requires state_block')
    if switches['compaction_current_progress'] and state_record != 'v2':
        raise ValueError('compaction_current_progress requires state_record v2')
    # "budget_skip_tokens" (an integer; off when absent) skips a compaction with fewer generated tokens
    # left than it when the episode is expected to end in this window (compaction.late_skip).
    budget_skip_tokens = config.get('budget_skip_tokens')
    if budget_skip_tokens is not None:
        if isinstance(budget_skip_tokens, bool) or not isinstance(budget_skip_tokens, int) or budget_skip_tokens < 1:
            raise ValueError('budget_skip_tokens must be a positive integer')
        if not config['compaction']:
            raise ValueError('budget_skip_tokens requires compaction')
    # "summary_references": "ranges" (summary_read_facts; "v1" by default) asks section 8 of the note
    # for the line ranges of what it leaves out, to reread only when needed (compaction.READ_FACTS_RANGES).
    summary_references = config.get('summary_references', 'v1')
    if summary_references not in SUMMARY_REFERENCES:
        raise ValueError(f'summary_references must be one of {list(SUMMARY_REFERENCES)}')
    if summary_references != 'v1' and not switches['summary_read_facts']:
        raise ValueError('summary_references ranges requires summary_read_facts')
    summary_prompt = prompt_version(config)
    # "trigger_fraction", "summary_tokens", "tail_tokens", "last_exchange_tokens": compaction_limits.
    limit_options = compaction_limits(config)
    limit_options.update(summary_options(config, switches['summary_thinking']))
    checkpoint = (Checkpoint(**limit_options, prompt=summary_prompt,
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
                             thinking=switches['summary_thinking'], ledger=switches['fact_ledger'],
                             generated_total=config['episode_generated_tokens'],
                             reattach=reattach, reattach_tokens=reattach_tokens,
                             reasoning=compaction_reasoning, environment_facts=switches['environment_facts'],
                             read_facts=switches['summary_read_facts'],
                             fit_summary=switches['compaction_fit_summary'], skip=switches['compaction_skip'],
                             state_record=state_record, observation_tokens=OBSERVATION_TOKENS,
                             budget_scale=switches['summary_budget_scale'], budget_skip_tokens=budget_skip_tokens,
                             resume_next_action=switches['resume_next_action'],
                             keep_cut_notice=switches['keep_cut_notice'], references=summary_references,
                             current_progress=switches['compaction_current_progress'])
                  if config['compaction'] else None)
    # "evaluate_messages": "v10" names the operation a CPU checker could not analyze and its line in
    # evaluate results (core.tool_result); absent or "v9" keeps the v9 wording.
    messages = evaluate_messages(config)
    # "evaluate_next_step": true adds a generic next_step to every evaluate result (core.NEXT_STEPS, by
    # status and stage); "v2" also tells a not_graded result whose kind repeats on the same bytes to
    # change the kernel (core.DETERMINISTIC_UNGRADED); off by default.
    evaluate_next_step = next_step_setting(config)
    # "evaluate_cpu_time": true adds to every evaluate result whose CPU gate ran how long the CPU checks
    # took against their limit (core.CPU_CHECK_TIME); off by default.
    evaluate_cpu_time = config.get('evaluate_cpu_time', False)
    if not isinstance(evaluate_cpu_time, bool):
        raise ValueError('evaluate_cpu_time must be true or false')
    # "finding_feedback": true, or a list of its parts (finding_feedback.PARTS), changes how a failed CPU
    # check's findings are shown: the most severe check, kernel.py locations first, grouped duplicates,
    # next steps by kind of defect and the full report as a sandbox file; off by default. Verdicts and
    # credit are unchanged.
    finding_feedback = finding_feedback_setting(config)
    # "evaluate_reuse": true answers an evaluate of bytes this episode already evaluated to a verdict with
    # that evaluation's report, marked as reused, instead of a new judge request (core.REUSED_RESULT);
    # off by default.
    evaluate_reuse = config.get('evaluate_reuse', False)
    if not isinstance(evaluate_reuse, bool):
        raise ValueError('evaluate_reuse must be true or false')
    # "check_reuse": true gives a CPU check command of the model the results of the steps that already finished on the same
    # bytes in this sandbox, or on the unchanged start kernel before the run (start_steps.py), and says so
    # (harness_check.Steps); evaluate's checks always run. Off by default.
    check_reuse = config.get('check_reuse', False)
    if not isinstance(check_reuse, bool):
        raise ValueError('check_reuse must be true or false')
    step_record = None
    if check_reuse and start is not None:
        step_record, said = start_steps.find(start, image, execution_runtime, sandbox_shape(task, shape))
        sample.metadata['tirx_start_steps'] = said
        if step_record is None:
            print(f'{directory.name}: start kernel {start.id}: its checks run as usual ({said["reason"]})', flush=True)
    # "export_check": true answers an evaluate of a kernel.py that parses but has no export of either
    # form with core.NO_EXPORT, without evaluating it or recording a candidate; off by default.
    export_check = config.get('export_check', False)
    if not isinstance(export_check, bool):
        raise ValueError('export_check must be true or false')
    # "deferred_remeasure": true, or {"delays_seconds", "horizon_seconds", "max_candidates"}, measures
    # again at the episode's end, with backoff, candidates the judge left without a verdict for one of
    # our reasons; only the reward reads the later verdicts (deferred_remeasure.py). Off by default.
    from .deferred_remeasure import parse as parse_deferred_remeasure
    deferred_remeasure = parse_deferred_remeasure(config.get('deferred_remeasure'))
    command_seconds, sandbox_memory = sandbox_limits(config)
    # "observation_elision": "v12j" shows a command output exactly one line over observation_lines whole
    # instead of replacing that line with the cut note (core.limit_lines); absent or "v10" keeps v10's.
    observation_elision = config.get('observation_elision', 'v10')
    if observation_elision not in OBSERVATION_ELISIONS:
        raise ValueError(f'observation_elision must be one of {list(OBSERVATION_ELISIONS)}')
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
    # "thinking_budget_close": "qwen" closes it with Qwen's early-stop instruction (core.QWEN_THINK_STOP)
    # in place of a bare close; absent or "bare" keeps core.THINK_CLOSE.
    think_close = config.get('thinking_budget_close', 'bare')
    if think_close not in THINK_CLOSES:
        raise ValueError(f'thinking_budget_close must be one of {list(THINK_CLOSES)}')
    if think_close != 'bare' and thinking_budget is None:
        raise ValueError('thinking_budget_close requires thinking_budget')
    # "cut_turn_close": "template" closes a turn cut at turn_generation_tokens with its thinking open as
    # the template closes a turn (core.CUT_TURN_CLOSES); absent or "bare" inserts only the turn end.
    cut_turn_close = config.get('cut_turn_close', 'bare')
    if cut_turn_close not in CUT_TURN_CLOSES:
        raise ValueError(f'cut_turn_close must be one of {list(CUT_TURN_CLOSES)}')
    # "reasoning_effort" renders every system block (the episode's, the summary request's and the
    # resumed context's) at that effort of the chat template (Qwen3.8: xhigh, medium or low); absent,
    # it is not passed and the template's default (xhigh) applies.
    reasoning_effort = config.get('reasoning_effort')
    if reasoning_effort is not None and reasoning_effort not in ('xhigh', 'medium', 'low'):
        raise ValueError('reasoning_effort must be one of xhigh, medium, low')
    phase_options = dict(max_context=window, max_observation_tokens=OBSERVATION_TOKENS,
        format_observation=observation_formatter(tokenizer, True), tools=tools, edit_tool=edit_tool,
        evaluate_messages=messages, episode_messages=limits, kernel_probe=kernel_probe,
        evaluate_next_step=evaluate_next_step, evaluate_cpu_time=evaluate_cpu_time, turn_cap_note=turn_cap_note,
        evaluate_reuse=evaluate_reuse, deferred_remeasure=deferred_remeasure, export_check=export_check,
        finding_feedback=finding_feedback,
        observation_elision=observation_elision,
        enable_thinking=True, include_progress=True, evaluate_final_candidate=True,
        instruction_text=instructions, compaction=checkpoint,
        low_context_tokens=config['low_context_tokens'],
        max_turn_tokens=config['turn_generation_tokens'], turn_closer=assistant_turn_end(tokenizer, True),
        max_output_lines=config['observation_lines'], deadline=deadline,
        # "first_correct_compaction": false keeps the full history into the optimization phase (it
        # compacts only at the normal trigger); absent or true summarizes at the first correct kernel.
        first_correct_compaction=config.get('first_correct_compaction', True),
        drop_cut_turns=config.get('drop_cut_turns', False) or cut_turn_keep == 'tail',
        cut_turn_keep=cut_turn_keep, cut_turn_keep_tokens=cut_turn_keep_tokens,
        cut_turn_note=switches['cut_turn_note'], warning_forecast=switches['warning_forecast'],
        thinking_budget=thinking_budget, think_close=THINK_CLOSES[think_close], cut_turn_close=cut_turn_close,
        reasoning_effort=reasoning_effort)
    if parallel:
        phase_options.update(parallel_tool_calls=parallel,
                             format_observations=observations_formatter(tokenizer, True))
    if stub is not None:
        phase_options['seeded_kernel'] = stub
    if start is not None:
        phase_options.update(start_kernel=start.source, start_grade=start_grade,
                             start_latency=lambda: shown_reference(start, start_grade),
                             start_correct=(lambda: reward_reference(start, start_grade)) if start_correct else None)
    try:
        async with open_sandbox(lambda: make_environment(image, task=task, runtime=execution_runtime,
                                    log_dir=directory / 'commands', memory=sandbox_memory, workspace_size='4g',
                                    command_timeout=command_seconds,
                                    shape=sandbox_shape(task, shape), start_kernel=start.sha256 if start else None,
                                    **({'check_reuse': True} if check_reuse else {}),
                                    **({'start_steps': step_record} if step_record else {}),
                                    step_seconds=episode_step_seconds(config, deferred_remeasure)),
                                directory / 'commands', tracker, retries=SANDBOX_RETRIES) as env:
            bootstrap = await env.run('mkdir -p /workspace/cargo && cp -r /opt/cargo/registry /workspace/cargo/ && test -x /usr/local/bin/apply_patch && test ! -e /workspace/kernel.py')
            if bootstrap['exit_code'] or bootstrap['timed_out']:
                raise RuntimeError('Empty-workspace bootstrap failed: ' + str(bootstrap))
            checked.load_check = getattr(env, 'load_check', None)
            unused = (getattr(env, 'ready', None) or {}).get('start_steps_unused')
            if unused:
                sample.metadata['tirx_start_steps'] = {'available': False, 'reason': f'the sandbox did not get the record: {unused}'}
                print(f'{directory.name}: start kernel {start.id}: its checks run as usual ({unused})', flush=True)
            if long_check_from_probe and check_reuse:
                async def kept_seconds(sha256):
                    try:
                        return await start_steps.kept_seconds(env, sha256)
                    finally:
                        tracker.call = 'evaluate'  # which asks: a failure after this is one of its sandboxes, not of env
                checked.kept_seconds = kept_seconds
            if runner:
                await run_tool.seed(env, launch_deadline=launch_deadline)
                env = gpu_run.RunnerEnvironment(env, gpu_run.GpuRunner(config['judge_url'], directory / 'gpu-runs',
                                                                       limit=gpu_run_limit,
                                                                       launch_deadline=launch_deadline,
                                                                       precompile=precompile_python, quick_exit=quick_exit,
                                                                       helpers_later=helpers_later,
                                                                       task=task, size=sandbox_shape(task, shape)))
            if stub is not None:
                await kernel_stub.seed(env, stub)
                (directory / 'kernel-stub.py').write_text(stub)
            if start is not None:
                await start_kernel.seed(env, start)
            await run_episode(args, sample, tokenizer, infer, env, evaluate,
                max_turns=config['episode_turns'], stop_on_correct=True,
                max_generated_tokens=config['episode_generated_tokens'], **phase_options)
            save(directory / 'first.json', sample.to_dict())
            if sample.status == sample.Status.ABORTED:
                reason = sample.metadata.get('tirx_performance_score', {}).get('failure_kind', 'unknown')
                if reason == 'wait_cap_no_candidate':
                    raise WaitCapExceeded('Shared-infrastructure waits reached the real-time cap before any '
                                          f'candidate; trace: {directory}')
                raise UngradedEpisode(f'Acquisition needs evaluator adjudication: {reason}; trace: {directory}')
            if sample.metadata.get('tirx_termination') == 'first_correct':
                await snapshot_workspace(env, directory, sample.metadata)
                best = sample.metadata['tirx_best']
                # One budget for the whole episode: the second segment gets what the first left.
                turns_left = config['episode_turns'] - len(sample.metadata['tirx_events'])
                generated_left = (config['episode_generated_tokens']
                                  - sample.metadata['tirx_token_costs']['generated_tokens'])
                passed = tool_result(best['report'], best['id'], best, messages=messages,
                                     next_steps=phase_options['evaluate_next_step'],
                                     cpu_time=phase_options['evaluate_cpu_time'],
                                     start_ms=shown_reference(start, start_grade) if start is not None else None)
                # A first-correct turn of several calls continues with a response for each call.
                results = sample.metadata.get('tirx_first_correct_results')
                ids = continuation_ids(phase_options, tokenizer)
                initial = continuation_observation(results or passed,
                    turns_left, window - len(sample.tokens), lambda observation: len(ids(observation)),
                    generated_left=generated_left if limits in GENERATED_STATED else None,
                    turn_tokens=config['turn_generation_tokens'] if turn_cap_note else None, version=limits)
                observation_ids = ids(initial)
                if len(observation_ids) > 4096:
                    raise ValueError('Continuation observation exceeds the fixed observation cap')
                if turns_left <= 0 or generated_left <= 0:
                    # The first passing evaluate used the episode's last turn or tokens.
                    sample.metadata['tirx_termination'] = 'turn_limit' if turns_left <= 0 else 'generated_token_limit'
                    sample.status = sample.Status.TRUNCATED
                elif len(sample.tokens) + len(observation_ids) >= window:
                    # Context exhaustion is a policy budget outcome, not a lost grade.
                    # The acquisition finalizer already scored the incumbent.
                    sample.metadata['tirx_termination'] = 'optimization_context_limit'
                    sample.status = sample.Status.TRUNCATED
                else:
                    await run_episode(args, sample, tokenizer, infer, env, evaluate,
                        max_turns=turns_left, stop_on_correct=False,
                        max_generated_tokens=generated_left,
                        continuation_observation=initial, **phase_options)
        score = sample.metadata.get('tirx_performance_score')
        if reward_options is not None and score is not None:
            # After both phases: the end of each scores in log1p (final_score).
            if start is not None and score.get('reward') is not None:
                sample.metadata['tirx_start_reference'] = await reward_reference(start, start_grade)
            terms = reward_terms(reward_options, sample.metadata)
            if start is not None:
                score = withhold_unjudged(score, terms, sample.metadata, start.sha256)
                if score['reward'] is None:
                    sample.status = sample.Status.ABORTED  # as core.finalize leaves an ungraded episode
            score = apply_reward_formula(score, terms)
            sample.metadata['tirx_performance_score'], sample.reward = score, score['reward']
        return export_episode(sample, allow_crossing=crossing, credit_mode=credit[0], credit_options=credit[1])
    except WaitCapExceeded as error:
        # Our waits took the episode to its real-time cap before it had any candidate, or the judge was not there for
        # its last one and no earlier one can be graded: it is excluded, never graded -1.
        cause = {'candidate_id': None, 'sha256': None, 'failure_kind': 'wait_cap_no_candidate',
                 'stage': 'episode', 'exit_code': None, 'error': str(error)}
        placeholder = exclude_ungraded(sample, error, directory, evaluation, causes=[cause])
        if placeholder is None:
            raise
        return [placeholder]
    except InferenceRejected as error:
        # SGLang rejected our request: not the model's doing, so the episode is excluded, never graded
        # (an evaluation rollout still stops the run).
        cause = {'candidate_id': None, 'sha256': None, 'failure_kind': 'inference_rejected',
                 'stage': 'inference', 'exit_code': None, 'error': str(error)[:500]}
        placeholder = exclude_ungraded(sample, error, directory, evaluation, causes=[cause])
        if placeholder is None:
            raise
        return [placeholder]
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
        # A run stop or cancel ends an in-flight episode here with its exception still propagating.
        ending = sys.exc_info()[1]
        mark_interrupted(sample, None if ending is handled_outside else ending)
        if clock is not None:
            sample.metadata['tirx_episode_clock'] = clock.record()
            episode_clock.CLOCK.reset(clock_token)
        save(directory / 'episode.json', sample.to_dict())
