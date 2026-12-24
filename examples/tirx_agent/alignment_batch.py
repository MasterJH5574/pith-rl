"""The trainer's side of the alignment check: judge a batch or a decision about it, leave episodes out, and keep the
per-token values of a batch that is held (one_step.guard_frozen_batch_pithtrain; alignment_hold.py is the driver's)."""
from pathlib import Path

GROUP_SIZE = 20
LOG_PROBS = ('log_probs', 'rollout_log_probs')


def group_of(episode):
    """slime numbers episodes in admission order, twenty a group (RolloutDataSource.get_samples)."""
    return episode // GROUP_SIZE


def leave_out(data, episodes):
    """(masked episodes, {kept episode: new advantage}, groups withheld) when `episodes` take no part in the batch.

    As training.post_process_rewards does with an ungraded episode: it has no loss, its group is normalized over the
    others, and a group with more than MAX_UNGRADED_PER_GROUP such siblings is withheld. The others' advantages are
    normalized again from their old ones, which only undoes the shift and the scale. (Speeds within 5% share one
    value; the shared value may still count an episode left out.)"""
    from statistics import mean, pstdev
    from .training import MAX_UNGRADED_PER_GROUP

    ids = [int(rid) for rid in data['rollout_ids']]
    active = {rid for rid, mask in zip(ids, data['loss_masks'], strict=True) if mask.any()}
    unknown = sorted(set(episodes) - active)
    if unknown:
        raise ValueError(f'Episodes {unknown} have no actions in this batch')
    masked, advantages, withheld = set(episodes), {}, []
    for group in sorted({group_of(rid) for rid in episodes}):
        members = {rid for rid in ids if group_of(rid) == group}
        kept = sorted((members & active) - set(episodes))
        if len(members) - len(kept) > MAX_UNGRADED_PER_GROUP:
            masked |= members
            withheld.append(group)
            continue
        old = {}
        for rid, reward in zip(ids, data['rewards'], strict=True):
            if rid in kept and old.setdefault(rid, float(reward)) != float(reward):
                raise ValueError('Cannot leave an episode out under a credit mode: its pieces have their own advantages')
        mu, sigma = mean(old.values()), pstdev(old.values())
        advantages.update({rid: (value - mu) / (sigma + 1e-6) for rid, value in old.items()})
    return masked, advantages, withheld


def without(data, masked):
    return {**data, 'loss_masks': [mask * 0 if int(rid) in masked else mask
                                   for rid, mask in zip(data['rollout_ids'], data['loss_masks'], strict=True)]}


def judge(data, episodes, limits, decision=None):
    """(report, (masked episodes, new advantages), the limits it was judged by) of the whole batch, under a decision
    if there is one. Changes nothing."""
    from .alignment_policy import change
    from .one_step import admit_batch

    action, standing = (decision or {}).get('action'), (decision or {}).get('standing') or {}
    if decision is not None and action not in ('accept', 'drop', 'skip'):
        raise ValueError(f'The trainer cannot apply the decision {action!r}')
    # What earlier decisions on this batch changed still counts (alignment_hold.settle).
    named = {int(rid) for rid in standing.get('episodes', [])}
    changes = dict(standing.get('limits', {}))
    if action == 'accept':
        changes.update(decision['limits'])
    if action == 'drop':
        named |= {int(rid) for rid in decision['episodes']}
    if changes:
        limits = change(limits, changes)
    masked, advantages, withheld = leave_out(data, named)
    if action == 'skip':
        masked, advantages = {int(rid) for rid in data['rollout_ids']}, {}
    report = admit_batch(without(data, masked), episodes, limits)
    first = report['batch_alignment']
    if not report['failed'] and first['drop_episodes']:
        named |= set(first['drop_episodes'])
        masked, advantages, withheld = leave_out(data, named)
        report = admit_batch(without(data, masked), episodes, limits)
        report['batch_alignment'].update({key: first[key] for key in ('before_drops', 'drop_episodes', 'episodes',
                                                                      'per_episode_warnings')})
    report.update(dropped_episodes=sorted(named), groups_withheld_by_drops=withheld)
    return report, (masked, advantages), limits


def prepare(data, plan):
    """The changes that `plan` (masked episodes, new advantages) makes to this rank's rollout data, as a function to
    call once every rank has agreed. Raises here, before anything changed, if the data does not have the shape that
    the change assumes.

    A context without loss still runs forward and backward, where NaN x 0 is NaN. One whose log-probs are not all
    finite therefore gets neutral tokens and log-probs: the model never sees again what broke it."""
    import torch

    def broken(i):
        return not all(torch.isfinite(torch.as_tensor(data[key][i])).all() for key in LOG_PROBS if key in data)

    masked, advantages = plan
    changes = []
    for i, rid in enumerate(map(int, data['rollout_ids'])):
        if (rid in masked or not data['loss_masks'][i].any()) and broken(i):
            changes += [(key, i, torch.zeros_like(data[key][i])) for key in ('tokens', *LOG_PROBS) if key in data]
        if rid in masked:
            changes.append(('loss_masks', i, torch.zeros_like(data['loss_masks'][i])))
            if 'rollout_mask_sums' in data:
                changes.append(('rollout_mask_sums', i, 0.))
        elif rid in advantages:
            old, new = float(data['rewards'][i]), advantages[rid]
            changes.append(('rewards', i, new))
            for key in ('advantages', 'returns'):
                if key in data:  # GRPO without a KL term: the episode's advantage at every token
                    values = data[key][i]
                    if not torch.allclose(values, torch.full_like(values, old)):
                        raise ValueError(f'The {key} are not the episode\'s advantage; cannot leave an episode out')
                    changes.append((key, i, torch.full_like(values, new)))

    def apply():
        for key, i, value in changes:
            data[key][i] = value
    return apply


def policy_versions(data, trained, bound, left_out=()):
    """Which policies sampled the batch: SGLang's version of every context's tokens against the version the trainer
    holds. `bound` is how many versions older a token may be. A context names the versions it spans, not each
    token's, so its actions count under its oldest, as does their k3_kl. left_out: episodes that will not train."""
    import torch

    if 'weight_versions' not in data:
        return {'trainer': trained, 'bound': bound, 'problems': ['the batch does not carry its policy versions']}
    ages, k3, problems = {}, {}, []
    for rid, versions, mask, new, old in zip(
            *(data[key] for key in ('rollout_ids', 'weight_versions', 'loss_masks', *LOG_PROBS)), strict=True):
        actions = int((mask != 0).sum())
        if not actions or int(rid) in left_out:
            continue
        if not versions or not all(str(v).isdigit() for v in versions):
            problems.append(f'episode {rid}: versions {list(versions)}')
            continue
        numbers = [int(v) for v in versions]
        age = trained - min(numbers)
        delta = (new - old).double()[mask != 0]
        ages[age] = ages.get(age, 0) + actions
        k3[age] = k3.get(age, 0.) + float((torch.expm1(delta) - delta).nan_to_num(nan=1e6, posinf=1e6).sum())
        if age > bound or max(numbers) > trained:
            problems.append(f'episode {rid}: versions {sorted(set(numbers))}, the trainer holds {trained}')
    return {'trainer': trained, 'bound': bound, 'problems': sorted(set(problems)),
            'actions_by_age': {str(age): ages[age] for age in sorted(ages)},
            'k3_kl_by_age': {str(age): k3[age] / ages[age] for age in sorted(ages)}}


def save_values(path, data):
    """This rank's contexts as the loss sees them, for a study without torch: numpy.load(path). The tokens arrays and
    the per-response ones are concatenated; total_lengths and response_lengths split them."""
    import numpy as np
    import torch

    def joined(key, dtype):
        return np.concatenate([torch.as_tensor(x).detach().cpu().numpy().astype(dtype) for x in data[key]])
    arrays = {'episode': np.array([int(rid) for rid in data['rollout_ids']]),
              'response_lengths': np.array([len(x) for x in data['loss_masks']]),
              'loss_masks': joined('loss_masks', np.int8), 'engine_logprobs': joined('rollout_log_probs', np.float32),
              'trainer_logprobs': joined('log_probs', np.float32)}
    if 'tokens' in data:
        arrays.update(tokens=joined('tokens', np.int32), total_lengths=np.array([len(x) for x in data['tokens']]))
    if 'rewards' in data:
        arrays['advantage'] = np.array([float(x) for x in data['rewards']])
    if 'weight_versions' in data:
        arrays['weight_versions'] = np.array([','.join(map(str, x)) for x in data['weight_versions']])
    path = Path(path)
    temporary = path.with_suffix('.tmp')
    with temporary.open('wb') as stream:
        np.savez(stream, **arrays)
    temporary.replace(path)


def metrics(report):
    """The check's W&B record: the batch's values, its worst episode's and, by position in the batch, each one's."""
    verdict = report.get('batch_alignment') or {}
    result = {'held': int(report['status'] == 'held'), 'dropped_episodes': len(report.get('dropped_episodes', [])),
              'warnings': len(verdict.get('warnings', [])),
              'version_problems': len((report.get('policy_versions') or {}).get('problems', []))}
    result.update({name.removeprefix('group_'): value for name, value in verdict.items()
                   if name.startswith('group_') and value is not None})
    result.update({f'k3_kl_by_age/{age}': value
                   for age, value in (report.get('policy_versions') or {}).get('k3_kl_by_age', {}).items()})
    rows = verdict.get('episodes', [])
    for name in ('k3_kl', 'mean_signed_ratio_error', 'outside_20_percent_fraction'):
        if rows:
            result[f'worst_episode_{name}'] = max((row[name] for row in rows), key=abs)
        result.update({f'episode_{name}/{row["episode"] % (2 * GROUP_SIZE):02d}': row[name] for row in rows})
    return {f'rollout/alignment/{name}': value for name, value in result.items()}
