"""Per-step results of an asynchronous TIRx run (run_async_pithtrain.sh), from what its guards and
episodes already write. For each authorized rollout r, in <run>/steps/rollout-<r>/:

  driver-result.json     the step's verdict: the alignment guard on its batch, the optimizer update
                         on every trainer rank, the groups it trained on (--groups per step, the
                         groups in flight) and how many policies behind the trainer their tokens
                         were sampled, against async_steps.staleness_bound
  rollout-timeline.json  rollout_timeline.py's wall-time breakdown of each of those groups: the
                         one-group layout ({group, episodes}) for one group per step, else
                         {groups: [{group, episodes}, ...]}

one_step_driver.py refreshes them while the run goes and once more at the end, whatever the outcome.
A step's groups are found from the episode IDs its guard checked (train/group-<g>-episode-<id>).

usage: async_step_results.py <run output dir> --steps N [--groups G] [--ranks 8]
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
        'status', 'actions', 'group_outside_20_percent_fraction', 'group_extreme_fraction',
        'extreme_tokens', 'failures')}
    excluded = sorted(int(e) for e in replay.get('excluded_episodes', []))
    episodes = sorted({int(e['episode']) for e in replay.get('episodes', [])} | set(excluded))
    traces = {e: sorted((output / 'train').glob(f'group-*-episode-{e}')) for e in episodes}
    groups = sorted({int(p.name.split('-')[1]) for paths in traces.values() for p in paths})
    result.update(episodes=len(episodes), groups=groups)
    # Ungraded episodes left out of training (training.excluded_episode), with the reason recorded.
    result['excluded_episodes'] = [{'episode': e, **(read_json(p / 'excluded.json') or {})}
                                   for e in excluded for p in traces[e]]
    # The trainer holds version r + 1 when it trains rollout r (the initial sync is version 1).
    versions = sorted({v for paths in traces.values() for p in paths for v in episode_versions(p)})
    result['policy_versions'] = versions
    result['trainer_version'] = rollout_id + 1
    result['max_staleness'] = rollout_id + 1 - min(versions) if versions else None
    result['staleness_bound'] = staleness_bound(groups_per_step)
    result['groups_expected'] = groups_per_step
    completions = [read_json(directory / f'optimizer-completed-rank-{rank}.json') for rank in range(ranks)]
    states = [c.get('status') if c else None for c in completions]
    result['optimizer'] = {'completed_ranks': states.count('completed'), 'ranks': ranks,
                           'grad_norm': (completions[0] or {}).get('grad_norm'),
                           'pruned_checkpoints': (completions[0] or {}).get('pruned_checkpoints')}
    problems = []
    if len(groups) != groups_per_step:
        problems.append(f'trained on groups {groups}, expected {groups_per_step} per step')
    if result['max_staleness'] is not None and result['max_staleness'] > result['staleness_bound']:
        problems.append(f"staleness {result['max_staleness']} above the bound {result['staleness_bound']}")
    result['problems'] = problems
    if replay.get('status') == 'failed' or 'failed' in states or problems:
        result['status'] = 'failed'
    elif replay.get('status') == 'passed' and states.count('completed') == ranks:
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
            'group', 'group_wall', 'finished_episodes', 'judge_calls', 'reused_rechecks', 'generated_tokens',
            'sandbox_nodes', 'sum', 'median_episode')} for timeline, _ in timelines]
        if len(timelines) == 1:
            result['timeline'] = result['timelines'][0]
    except Exception as error:
        result['timeline_error'] = repr(error)
    return result


def summarize(output, steps, ranks, groups_per_step=1):
    """Write driver-result.json for every step that has started; skip steps already final."""
    results = []
    for rollout_id in range(steps):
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
    parser.add_argument('--groups', type=int, default=1, help='groups per step (TIRX_GROUPS_IN_FLIGHT)')
    parser.add_argument('--ranks', type=int, default=8)
    args = parser.parse_args()
    for result in summarize(args.run, args.steps, args.ranks, args.groups):
        print(json.dumps({k: result.get(k) for k in (
            'rollout_id', 'status', 'groups', 'policy_versions', 'max_staleness', 'problems', 'optimizer')}))


if __name__ == '__main__':
    main()
