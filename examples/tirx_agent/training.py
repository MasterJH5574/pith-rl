"""Episode-to-trainer contract; normalization never treats context segments as siblings."""
from copy import deepcopy
import math

from .performance_reward import VERSION, group_advantages


class UngradedEpisode(RuntimeError):
    """Withhold the group instead of training on an unknown reward or resampling it."""


def export_episode(sample, allow_crossing=False):
    """One training sample per context segment of a graded episode. With allow_crossing (in-place
    weight syncs, async_steps.allows_policy_crossing) the episode may span policy versions; each
    segment then carries a subset of them."""
    from slime.utils.types import Sample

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
    result = []
    for number, context in enumerate(contexts):
        tokens, length, mask, logps = (context[k] for k in ('tokens','response_length','loss_mask','rollout_log_probs'))
        if not (0 <= length < len(tokens) and len(mask) == len(logps) == length):
            raise ValueError('Misaligned context or missing prompt before the first target')
        if any(m not in (0,1) for m in mask) or not all(math.isfinite(p) for p in logps):
            raise ValueError('Invalid loss mask or behavior log-probabilities')
        if not any(mask):
            continue  # A resumed context with no sampled action has no training loss.
        context_versions = set(context.get('weight_versions', []))
        if (not context_versions or not context_versions <= set(versions)
                or (not allow_crossing and context_versions != set(versions))):
            raise ValueError('Context policy provenance is missing or differs from its episode')
        segment = Sample(group_index=sample.group_index, index=sample.index, rollout_id=episode_id,
                         prompt=sample.prompt, tokens=list(tokens), response_length=length,
                         loss_mask=list(mask), rollout_log_probs=list(logps),
                         weight_versions=list(context['weight_versions']), reward=sample.reward,
                         status=sample.status, metadata={
                             'task_id':score['task_id'], 'tirx_episode_id':episode_id,
                             'tirx_segment':number, 'tirx_context_kind':context['kind'],
                             'tirx_policy_versions':list(versions),
                             'tirx_performance_score':deepcopy(score),
                             'tirx_trace_directory':sample.metadata.get('tirx_trace_directory')})
        segment._validate_response_metadata_lengths()
        result.append(segment)
    if not result:
        raise ValueError('No sampled actions to train')
    if sum(sum(s.loss_mask) for s in result) != sample.metadata['tirx_token_costs']['generated_tokens']:
        raise ValueError('Export lost or duplicated sampled tokens, including compaction summaries')
    return result


def post_process_rewards(args, samples):
    """Return raw rewards and one group-relative advantage per context segment."""
    if args.n_samples_per_prompt != 20:
        raise ValueError('The pinned normalization recipe requires twenty sibling episodes')
    if args.normalize_advantages:
        raise ValueError('Disable trainer-wide advantage whitening; normalize once per episode group')
    from .async_steps import allows_policy_crossing
    # Siblings of an asynchronous group may differ in the policies they ran under (a weight sync
    # paused them in place); slime's TIS/MIS correction in the loss accounts for each token's.
    crossing = allows_policy_crossing(args)
    groups = {}
    segments = set()
    for sample in samples:
        meta = sample.metadata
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
        episodes = groups.setdefault(sample.group_index, {})
        record = (score, versions)
        if sample.rollout_id in episodes and episodes[sample.rollout_id] != record:
            raise ValueError('Segments disagree on their episode score or policy')
        episodes[sample.rollout_id] = record
    advantages = {}
    for group_id, episodes in groups.items():
        if len({v for _,v in episodes.values()}) != 1 and not crossing:
            raise ValueError('The initial smoke group must use a single frozen policy')
        ids = list(episodes)
        values = group_advantages([episodes[i][0] for i in ids])
        if values is None:
            raise UngradedEpisode('Normalization withheld for an incomplete group')
        advantages.update({(group_id,i):value for i,value in zip(ids,values,strict=True)})
    return [s.reward for s in samples], [advantages[(s.group_index,s.rollout_id)] for s in samples]
