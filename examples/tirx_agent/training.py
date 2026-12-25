"""Episode-to-trainer contract; normalization never treats context segments as siblings."""
from copy import deepcopy
import math

from .credit import metrics as credit_metrics, optimization_advantages
from .performance_reward import VERSION, group_advantages


class UngradedEpisode(RuntimeError):
    """An episode without a verified grade. generate.py excludes it from training
    (exclusion_causes, excluded_episode); only an inference abort or an evaluation rollout, which
    have no candidates to blame, stop the run instead."""


def failure_cause(candidate, stage=None):
    """The record of one candidate that left its episode ungraded: its kind, stage, exit code and
    the tail of its own error message; gpu_passed when the CPU checks did not finish and the kernel passed the GPU tests."""
    report = candidate['report']
    errors = ([report.get('error')] + [item.get('error') for item in (report.get('cpu_checks') or {}).values()
                                       if isinstance(item, dict)] + [report.get('checker_error')])
    return {'candidate_id': candidate.get('id'), 'sha256': candidate.get('sha256') or report.get('sha256'),
            'failure_kind': report.get('failure_kind'), 'stage': stage or report.get('stage'),
            'exit_code': report.get('exit_code'),
            'error': next((str(error)[-500:] for error in errors if error), None),
            **({'gpu_passed': True} if report.get('gpu_unchecked_pass') else {})}

# A group trains when at most this many of its twenty siblings are excluded, and normalizes over
# the graded ones. With more, the whole group is withheld: every sibling leaves the loss
# (post_process_rewards). A step whose groups are all withheld skips its optimizer update
# (one_step.guard_optimizer_step_pithtrain); the run goes on either way. Half the group while the
# task set and checkers are still in development, so exclusions show up in the logs instead of
# costing whole groups; revisit once exclusions are rare.
MAX_UNGRADED_PER_GROUP = 10

# An evaluation system that fails on most candidates is broken itself (an image, harness or GPU
# fault), not judging hard kernels: excluding them all would train on nothing without anyone
# noticing. A step whose excluded episodes exceed this fraction counts toward the streak; this many in a row stop the run.
MAX_EXCLUDED_FRACTION = .5
MAX_EXCLUDED_STEPS = 2
_excluded_streak = [0]


class SystemicCheckerFailure(RuntimeError):
    """Most episodes of consecutive steps were excluded as ungraded."""


def note_step_exclusions(excluded, episodes, causes=None):
    """Log one step's exclusions by cause and track its excluded share; raise SystemicCheckerFailure
    on MAX_EXCLUDED_STEPS mostly excluded steps in a row. A step at or under the fraction resets
    the streak."""
    if excluded:
        print(f'Step exclusions: {excluded} of {episodes} episodes, by cause {dict(sorted((causes or {}).items()))}',
              flush=True)
    if episodes and excluded / episodes > MAX_EXCLUDED_FRACTION:
        _excluded_streak[0] += 1
        print(f'{excluded} of {episodes} episodes excluded as ungraded '
              f'({_excluded_streak[0]} such step(s) in a row)', flush=True)
        if _excluded_streak[0] >= MAX_EXCLUDED_STEPS:
            raise SystemicCheckerFailure(
                f'{_excluded_streak[0]} steps in a row excluded more than {MAX_EXCLUDED_FRACTION:.0%} of '
                'their episodes as ungraded; the evaluation system itself is likely broken')
    else:
        _excluded_streak[0] = 0


def exclusion_causes(sample):
    """The candidates that left a training episode ungraded; None when it is not ungraded or an
    inference abort ended it (no candidate to blame), and the episode stops the run.

    An episode is ungraded when it verified no kernel, or none faster than its start kernel, and some
    candidate reached no verdict (performance_reward.no_incumbent_score, withhold_unjudged; every candidate
    without a verdict is listed), or when its winner's evaluation could not be verified (performance_reward.final_score).
    Whatever the cause (the CPU checker, the GPU worker, the GPU or the judge's time limit), the episode
    is excluded from training, not graded."""
    from .performance_reward import failure_credit

    meta = sample.metadata
    score = meta.get('tirx_performance_score') or {}
    if meta.get('tirx_termination') == 'inference_abort' or 'reward' not in score or score['reward'] is not None:
        return None
    if score.get('failure_kind') != 'ungraded':
        # The winner's evaluation is not one this calibration can verify: neither confirmed nor refuted.
        best = meta.get('tirx_best') or {}
        return [failure_cause({'id': best.get('id'), 'sha256': best.get('sha256'),
                               'report': meta.get('tirx_report') or {}}, stage='final_score')]
    causes = [failure_cause(c) for c in meta.get('tirx_candidates', [])
              if failure_credit(c['report']) is None and not (c['report'].get('correct') and c['report'].get('eligible', True))]
    if meta.get('tirx_terminal_unjudged'):
        judge = meta.get('tirx_terminal_judge_failure')
        causes.append(failure_cause({'report': {'failure_kind': 'judge_unavailable' if judge else 'sandbox_infrastructure',
                                                'error': judge or meta.get('tirx_terminal_sandbox_failure')}},
                                    stage='final_evaluation'))
    return causes or None


def excluded_episode(sample, reason, causes):
    """slime's placeholder for a sample that takes no part in the loss (Sample.remove_sample, as
    examples/coding_agent_rl does for an aborted instance): one masked token, reward 0, status FAILED.
    FAILED, not ABORTED: the fully-async worker requeues a group with an ABORTED sample, which would
    resample it. post_process_rewards leaves the episode out of its group's normalization; slime's
    own GRPO path would not (--rollout-sample-filter-path: remove_sample does not affect it)."""
    from slime.utils.types import Sample

    episode_id = sample.rollout_id if sample.rollout_id is not None else sample.index
    if episode_id is None or sample.group_index is None:
        raise ValueError('Training requires explicit episode and sibling-group identities')
    if not causes:
        raise ValueError('An excluded episode needs the candidates that left it ungraded')
    record = {'reason': reason,
              'failure_kind': (sample.metadata.get('tirx_performance_score') or {}).get('failure_kind'),
              'failure_kinds': sorted({str(c['failure_kind']) for c in causes}), 'candidates': causes}
    sample.metadata['tirx_excluded'] = record
    placeholder = Sample(group_index=sample.group_index, index=sample.index, rollout_id=episode_id,
                         prompt=sample.prompt, tokens=[0, 0], response_length=1, loss_mask=[0],
                         rollout_log_probs=[0.], weight_versions=list(sample.weight_versions or []),
                         reward=0., status=Sample.Status.FAILED, remove_sample=True, metadata={
                             'task_id':sample.metadata.get('task_id'), 'tirx_episode_id':episode_id,
                             'tirx_segment':0, 'tirx_context_kind':'excluded', 'tirx_excluded':record,
                             'tirx_policy_versions':list(sample.metadata.get('tirx_policy_versions', [])),
                             'tirx_trace_directory':sample.metadata.get('tirx_trace_directory')})
    placeholder._validate_response_metadata_lengths()
    return placeholder


def export_episode(sample, allow_crossing=False, credit_mode='episode', credit_options=None):
    """One training sample per context segment of a graded episode. With allow_crossing (in-place
    weight syncs, async_steps.allows_policy_crossing) the episode may span policy versions; each
    segment then carries a subset of them.

    credit_mode other than 'episode' (credit.py) also cuts contexts at the episode's credit
    boundaries: one sample per piece, each tagged tirx_credit with its logical segment, phase and
    reward. tirx_segment then numbers the pieces and tirx_context their context."""
    from slime.utils.types import Sample
    from .credit import loss_scales, pieces, plan, resolve

    credit_mode, credit_options = resolve(credit_mode, credit_options)

    score = sample.metadata.get('tirx_performance_score')
    if sample.status == Sample.Status.ABORTED or not score or score.get('reward') is None:
        raise UngradedEpisode('Episode has no verified terminal grade; preserve it for adjudication.')
    if sample.reward != score['reward'] or not math.isfinite(sample.reward):
        raise ValueError('Sample and terminal score disagree')
    versions = sample.metadata.get('tirx_policy_versions', [])
    if not versions or (len(versions) != 1 and not allow_crossing):
        raise ValueError('Initial RL smoke requires exactly one recorded policy version per episode')
    episode_id = sample.rollout_id if sample.rollout_id is not None else sample.index
    if episode_id is None or sample.group_index is None:
        raise ValueError('Training requires explicit episode and sibling-group identities')
    contexts = list(sample.metadata.get('tirx_closed_segments', []))
    contexts.append({'kind':'execution', 'tokens':sample.tokens, 'response_length':sample.response_length,
                     'loss_mask':sample.loss_mask, 'rollout_log_probs':sample.rollout_log_probs,
                     'weight_versions':sample.weight_versions})
    for context in contexts:
        tokens, length, mask, logps = (context[k] for k in ('tokens','response_length','loss_mask','rollout_log_probs'))
        if not (0 <= length < len(tokens) and len(mask) == len(logps) == length):
            raise ValueError('Misaligned context or missing prompt before the first target')
        if any(m not in (0,1) for m in mask) or not all(math.isfinite(p) for p in logps):
            raise ValueError('Invalid loss mask or behavior log-probabilities')
    if credit_mode == 'episode':
        # One piece per context, as before credit modes existed.
        layout, credit = [(n, 0, c['response_length'], None) for n, c in enumerate(contexts)], None
    else:
        credit = plan(sample.metadata, credit_mode, credit_options)
        layout = list(pieces(contexts, credit['cuts']))
    result = []
    for number, start, end, logical in layout:
        context = contexts[number]
        tokens, length, mask, logps = (context[k] for k in ('tokens','response_length','loss_mask','rollout_log_probs'))
        if not any(mask[start:end]):
            continue  # A resumed context with no sampled action has no training loss.
        context_versions = set(context.get('weight_versions', []))
        if (not context_versions or not context_versions <= set(versions)
                or (not allow_crossing and context_versions != set(versions))):
            raise ValueError('Context policy provenance is missing or differs from its episode')
        # A piece's prompt is everything in its context before it; its response ends at `end`.
        prompt = len(tokens) - length
        segment = Sample(group_index=sample.group_index, index=sample.index, rollout_id=episode_id,
                         prompt=sample.prompt, tokens=list(tokens[:prompt + end]), response_length=end - start,
                         loss_mask=list(mask[start:end]), rollout_log_probs=list(logps[start:end]),
                         weight_versions=list(context['weight_versions']), reward=sample.reward,
                         status=sample.status, metadata={
                             'task_id':score['task_id'], 'tirx_episode_id':episode_id,
                             'tirx_segment':number if credit is None else len(result),
                             'tirx_context_kind':context['kind'],
                             'tirx_policy_versions':list(versions),
                             'tirx_performance_score':deepcopy(score),
                             'tirx_trace_directory':sample.metadata.get('tirx_trace_directory')})
        if credit is not None:
            segment.metadata['tirx_context'] = number
            segment.metadata['tirx_credit'] = {'mode':credit_mode, 'segment':logical,
                                               **credit['segments'][logical]}
        segment._validate_response_metadata_lengths()
        result.append(segment)
    if not result:
        raise ValueError('No sampled actions to train')
    if sum(sum(s.loss_mask) for s in result) != sample.metadata['tirx_token_costs']['generated_tokens']:
        raise ValueError('Export lost or duplicated sampled tokens, including compaction summaries')
    if credit is not None:
        masks = {}
        for row in result:
            logical = row.metadata['tirx_credit']['segment']
            masks[logical] = masks.get(logical, 0) + sum(row.loss_mask)
        scales = loss_scales(masks) if credit_options['segment_mean_loss'] else {s: 1. for s in masks}
        optimization = sorted(s for s in masks if credit['segments'][s]['phase'] == 'optimization')
        episode = {'mode':credit_mode, 'options':credit_options, 'summary':credit['summary'],
                   'cuts':[list(c) for c in credit['cuts']],
                   'acquisition_segments':sum(1 for s in masks if credit['segments'][s]['phase'] == 'acquisition'),
                   'optimization_segments':len(optimization),
                   'optimization_rewards':[credit['segments'][s]['reward'] for s in optimization]}
        for row in result:
            record = row.metadata['tirx_credit']
            record['loss_scale'] = scales[record['segment']]
            record['episode'] = deepcopy(episode)
    return result


def post_process_rewards(args, samples):
    """Return raw rewards and one group-relative advantage per context segment.

    Each group (sibling set, group_index) normalizes on its own, also when a step trains several.
    An excluded episode (excluded_episode) gets advantage 0 and leaves its group's normalization,
    which runs over the graded siblings. A group with more than MAX_UNGRADED_PER_GROUP excluded is
    withheld: advantage 0 for all twenty, and each of its samples is marked remove_sample, so
    slime's batch builder masks it out of the loss after this hook. The step's other groups train.

    Under a credit mode (credit.py; the samples carry tirx_credit) the acquisition samples keep the
    advantage above, and the optimization segments of a group are normalized among themselves
    (credit.optimization_advantages); each advantage is then multiplied by its loss_scale."""
    if args.n_samples_per_prompt != 20:
        raise ValueError('The pinned normalization recipe requires twenty sibling episodes')
    if args.normalize_advantages:
        raise ValueError('Disable trainer-wide advantage whitening; normalize once per episode group')
    from .async_steps import allows_policy_crossing
    # Siblings of an asynchronous group may differ in the policies they ran under (a weight sync
    # paused them in place); slime's TIS/MIS correction in the loss accounts for each token's.
    crossing = allows_policy_crossing(args)
    groups, excluded = {}, {}
    segments = set()
    modes, optimization = {}, {}
    for sample in samples:
        meta = sample.metadata
        # A sibling of a group withheld by an earlier call (tirx_withheld) is graded, not excluded.
        if (sample.remove_sample and 'tirx_withheld' not in meta) or 'tirx_excluded' in meta:
            if not (sample.remove_sample and 'tirx_excluded' in meta and not any(sample.loss_mask)
                    and sample.rollout_id == meta['tirx_episode_id']):
                raise ValueError('An excluded episode must be a masked remove_sample placeholder')
            if sample.rollout_id in excluded.setdefault(sample.group_index, set()):
                raise ValueError('Duplicate excluded episode')
            excluded[sample.group_index].add(sample.rollout_id)
            continue
        key = (sample.group_index, sample.rollout_id)
        segment_key = (*key, meta['tirx_segment'])
        if segment_key in segments:
            raise ValueError('Duplicate training context')
        segments.add(segment_key)
        if sample.rollout_id != meta['tirx_episode_id']:
            raise ValueError('Segment lost its episode identity')
        score = meta['tirx_performance_score']
        if score.get('reward') is None:
            raise UngradedEpisode('Incomplete group has an ungraded sibling')
        if score['version'] != VERSION or sample.reward != score['reward']:
            raise ValueError('Reward/version mismatch')
        versions = tuple(meta['tirx_policy_versions'])
        if not versions or (len(versions) != 1 and not crossing):
            raise ValueError('Mixed or missing episode policy version')
        credit = meta.get('tirx_credit')
        modes.setdefault(sample.group_index, set()).add(credit['mode'] if credit else 'episode')
        if credit and credit['phase'] == 'optimization':
            logical = (sample.group_index, sample.rollout_id, credit['segment'])
            if optimization.setdefault(logical, credit['reward']) != credit['reward']:
                raise ValueError('Pieces of one credit segment disagree on its reward')
        episodes = groups.setdefault(sample.group_index, {})
        record = (score, versions, credit and credit['episode'])
        if sample.rollout_id in episodes and episodes[sample.rollout_id] != record:
            raise ValueError('Segments disagree on their episode score or policy')
        episodes[sample.rollout_id] = record
    advantages, withheld = {}, {}  # withheld: {group: why}
    for group_id in sorted(groups.keys() | excluded.keys()):
        episodes, dropped = groups.get(group_id, {}), excluded.get(group_id, set())
        if dropped & episodes.keys():
            raise ValueError('An episode is both graded and excluded')
        if len(episodes) + len(dropped) != 20:
            raise ValueError('Expected 20 siblings, graded or excluded')
        if len({v for _,v,_ in episodes.values()}) > 1 and not crossing:
            raise ValueError('The initial smoke group must use a single frozen policy')
        advantages.update({(group_id,i):0. for i in dropped})
        if len(dropped) > MAX_UNGRADED_PER_GROUP:
            withheld[group_id] = f'{len(dropped)} excluded siblings'
            advantages.update({(group_id,i):0. for i in episodes})
            print(f'Group {group_id} withheld from training: {len(dropped)} excluded siblings, above '
                  f'{MAX_UNGRADED_PER_GROUP}: {sorted(dropped)}', flush=True)
            continue
        if any(score.get('reward_formula') != next(iter(episodes.values()))[0].get('reward_formula')
               for score, _, _ in episodes.values()):
            # E.g. parts of a requeued group that timed the start kernel on a drifted judge (start_grade.py).
            withheld[group_id] = 'siblings graded under different reward terms'
            advantages.update({(group_id,i):0. for i in episodes})
            print(f'Group {group_id} withheld from training: {withheld[group_id]}', flush=True)
            continue
        ids = list(episodes)
        values = group_advantages([episodes[i][0] for i in ids], excluded=len(dropped))
        if values is None:
            raise UngradedEpisode('Normalization withheld for an incomplete group')
        advantages.update({(group_id,i):value for i,value in zip(ids,values,strict=True)})
        if len(modes.get(group_id, set())) > 1:
            raise ValueError(f'Group {group_id} mixes credit modes {sorted(modes[group_id])}')
        pool = sorted(k for k in optimization if k[0] == group_id)
        values = optimization_advantages([(k[1], optimization[k]) for k in pool])
        advantages.update(zip(pool, values, strict=True))
    causes = {}
    for sample in samples:
        for kind in (sample.metadata.get('tirx_excluded') or {}).get('failure_kinds', ()):
            if sample.remove_sample and 'tirx_withheld' not in sample.metadata:
                causes[kind] = causes.get(kind, 0) + 1
    note_step_exclusions(sum(map(len, excluded.values())),
                         sum(map(len, excluded.values())) + sum(map(len, groups.values())), causes)
    for sample in samples:
        if sample.group_index in withheld and 'tirx_excluded' not in sample.metadata:
            sample.metadata['tirx_withheld'] = withheld[sample.group_index]
            sample.remove_sample = True  # BatchBuilder.convert zeroes its loss mask after this hook
    def advantage(sample):
        credit = sample.metadata.get('tirx_credit')
        if credit is None:
            return advantages[(sample.group_index,sample.rollout_id)]
        if sample.group_index in withheld:
            return 0.
        key = (sample.group_index, sample.rollout_id)
        if credit['phase'] == 'optimization':
            key += (credit['segment'],)
        return advantages[key] * credit['loss_scale']
    return [s.reward for s in samples], [advantage(s) for s in samples]


def log_credit_metrics(rollout_id, args, samples, extra_metrics, rollout_time):
    """slime --custom-rollout-log-function-path: per-step credit metrics (credit.metrics) next to
    slime's own rollout metrics, which still run (returns False). Nothing under credit_mode 'episode'."""
    flat = [s for item in samples for s in (item if isinstance(item, list) else [item])]
    episodes = {}
    for sample in flat:
        credit = (sample.metadata or {}).get('tirx_credit')
        if credit is not None:
            episodes[(sample.group_index, sample.rollout_id)] = credit['episode']
    values = credit_metrics(list(episodes.values()))
    if values:
        from slime.observability import logging_utils
        from slime.observability.metric_utils import compute_rollout_step

        print(f'tirx credit {rollout_id}: {values}', flush=True)
        logging_utils.log(args, {**values, 'rollout/step': compute_rollout_step(args, rollout_id)},
                          step_key='rollout/step')
    return False
