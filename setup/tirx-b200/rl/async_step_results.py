"""Per-step results of an asynchronous TIRx run (run_async_pithtrain.sh), from what its guards and
episodes already write. For each authorized rollout r, in <run>/steps/rollout-<r>/:

  driver-result.json     the step's verdict: the alignment guard on its batch, the optimizer update
                         on every trainer rank, the groups it trained on (--groups per step, the
                         groups in flight) and how many policies behind the trainer their tokens
                         were sampled, against async_steps.staleness_bound; and the ungraded
                         episodes excluded from training (excluded_episodes, excluded_count,
                         reasons from their excluded.json), the groups withheld for too many of
                         them (withheld_groups), and whether the whole step was (withheld: its
                         update skipped on every rank)
  rollout-timeline.json  rollout_timeline.py's wall-time breakdown of each of those groups: the
                         one-group layout ({group, episodes}) for one group per step, else
                         {groups: [{group, episodes}, ...]}

one_step_driver.py refreshes them while the run goes and once more at the end, whatever the outcome.
A step's groups are found from the episode IDs its guard checked (train/group-<g>-episode-<id>).
A resumed attempt (--start S, the committed step it continued from) reports rollouts S .. N - 1;
the earlier ones are in the results of the attempts that trained them.

usage: async_step_results.py <run output dir> --steps N [--start S] [--groups G] [--ranks 8]
"""
import argparse
import json
from pathlib import Path
import sys

from rollout_timeline import group_timeline

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from examples.tirx_agent.async_steps import staleness_bound  # noqa: E402

FINAL = ('passed', 'failed')


def write_json(path, value):
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, indent=2))
    temporary.replace(path)


def read_json(path):
    try:
        return json.loads(path.read_text())
    except (OSError, ValueError):
        return None


def episode_versions(directory):
    """The policy versions one episode sampled under, from its episode.json."""
    record = read_json(directory / 'episode.json') or {}
    versions = (record.get('metadata') or {}).get('tirx_policy_versions') or record.get('weight_versions') or []
    return sorted({int(v) for v in versions if str(v).isdigit()})


def step_result(output, rollout_id, ranks, groups_per_step=1):
    """The verdict of one rollout, or None before its guard ran."""
    output = Path(output)
    directory = output / 'steps' / f'rollout-{rollout_id}'
    replay = read_json(directory / 'fresh-replay-rank-0.json')
    if replay is None:
        return None
    result = {'rollout_id': rollout_id, 'replay_status': replay.get('status')}
    alignment = replay.get('batch_alignment') or {}
    result['batch_alignment'] = {k: alignment.get(k) for k in (
        'status', 'policy', 'actions', 'group_k3_kl', 'group_mean_signed_ratio_error',
        'group_outside_20_percent_fraction', 'group_extreme_fraction',
        'extreme_tokens', 'failures', 'warnings', 'per_episode_warnings')}
    # Left out by the policy's per-episode limit or by a decision (alignment_hold.py), and that decision.
    dropped = set(replay.get('dropped_episodes', []))
    result.update(dropped_episodes=sorted(dropped), decision=replay.get('decision'),
                  policy_version_problems=(replay.get('policy_versions') or {}).get('problems'))
    # The guard lists every episode without actions: an ungraded one excluded from training
    # (training.excluded_episode, with excluded.json in its trace), or a sibling of a group
    # withheld for more than MAX_UNGRADED_PER_GROUP of those (training.post_process_rewards).
    masked = sorted(int(e) for e in replay.get('excluded_episodes', []))
    episodes = sorted({int(e['episode']) for e in replay.get('episodes', [])} | set(masked))
    traces = {e: sorted((output / 'train').glob(f'group-*-episode-{e}')) for e in episodes}
    groups = sorted({int(p.name.split('-')[1]) for paths in traces.values() for p in paths})
    result.update(episodes=len(episodes), groups=groups)
    excluded = [{'episode': e, 'group': int(p.name.split('-')[1]), **record}
                for e in masked for p in traces[e] if (record := read_json(p / 'excluded.json')) is not None]
    result['excluded_episodes'] = excluded
    result['excluded_count'] = len(excluded)
    result['withheld_groups'] = sorted({int(p.name.split('-')[1]) for e in masked for p in traces[e]
                                        if e not in dropped and not (p / 'excluded.json').exists()})
    result['withheld'] = bool(replay.get('withheld'))
    # The trainer holds version r + 1 when it trains rollout r (the initial sync is version 1).
    versions = sorted({v for paths in traces.values() for p in paths for v in episode_versions(p)})
    result['policy_versions'] = versions
    result['trainer_version'] = rollout_id + 1
    result['max_staleness'] = rollout_id + 1 - min(versions) if versions else None
    result['staleness_bound'] = staleness_bound(groups_per_step)
    result['groups_expected'] = groups_per_step
    completions = [read_json(directory / f'optimizer-completed-rank-{rank}.json') for rank in range(ranks)]
    states = [c.get('status') if c else None for c in completions]
    # A withheld step (every group withheld) skips its update on every rank ('skipped').
    finished = 'skipped' if result['withheld'] else 'completed'
    result['optimizer'] = {'completed_ranks': states.count('completed'), 'skipped_ranks': states.count('skipped'),
                           'ranks': ranks,
                           'grad_norm': (completions[0] or {}).get('grad_norm'),
                           'pruned_checkpoints': (completions[0] or {}).get('pruned_checkpoints')}
    problems = []
    if len(groups) != groups_per_step:
        problems.append(f'trained on groups {groups}, expected {groups_per_step} per step')
    if result['max_staleness'] is not None and result['max_staleness'] > result['staleness_bound']:
        problems.append(f"staleness {result['max_staleness']} above the bound {result['staleness_bound']}")
    if any(s not in (None, 'failed', finished) for s in states):
        problems.append(f'optimizer {sorted({s for s in states if s})} on a step expected {finished}')
    result['problems'] = problems
    if replay.get('status') == 'held':
        result['status'] = 'held'
    elif replay.get('status') == 'failed' or 'failed' in states or problems:
        result['status'] = 'failed'
    elif replay.get('status') == 'passed' and states.count(finished) == ranks:
        result['status'] = 'passed'
    else:
        result['status'] = 'incomplete'
    try:  # a timeline is a report, never a verdict
        timelines = [group_timeline(output, group) for group in groups]
        if len(timelines) == 1:
            timeline, rows = timelines[0]
            write_json(directory / 'rollout-timeline.json', {'group': timeline, 'episodes': rows})
        elif timelines:
            write_json(directory / 'rollout-timeline.json',
                       {'groups': [{'group': timeline, 'episodes': rows} for timeline, rows in timelines]})
        result['timelines'] = [{k: timeline[k] for k in (
            'group', 'group_wall', 'finished_episodes', 'judge_calls', 'reused_rechecks', 'pregraded_requests',
            'generated_tokens', 'sandbox_nodes', 'sum', 'median_episode')} for timeline, _ in timelines]
        if len(timelines) == 1:
            result['timeline'] = result['timelines'][0]
    except Exception as error:
        result['timeline_error'] = repr(error)
    return result


def summarize(output, steps, ranks, groups_per_step=1, start=0):
    """Write driver-result.json for every step from `start` that has started; skip steps already
    final."""
    results = []
    for rollout_id in range(start, steps):
        path = Path(output) / 'steps' / f'rollout-{rollout_id}' / 'driver-result.json'
        previous = read_json(path)
        if previous and previous.get('status') in FINAL and 'timelines' in previous:
            results.append(previous)
            continue
        result = step_result(output, rollout_id, ranks, groups_per_step)
        if result is None:
            break
        write_json(path, result)
        results.append(result)
    return results


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('run')
    parser.add_argument('--steps', type=int, required=True)
    parser.add_argument('--start', type=int, default=0, help='first rollout of this attempt (a resume)')
    parser.add_argument('--groups', type=int, default=1, help='groups per step (TIRX_GROUPS_IN_FLIGHT)')
    parser.add_argument('--ranks', type=int, default=8)
    args = parser.parse_args()
    for result in summarize(args.run, args.steps, args.ranks, args.groups, args.start):
        print(json.dumps({k: result.get(k) for k in (
            'rollout_id', 'status', 'groups', 'policy_versions', 'max_staleness', 'excluded_count',
            'withheld_groups', 'problems', 'optimizer')}))


if __name__ == '__main__':
    main()
