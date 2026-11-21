"""Per-step results of an asynchronous TIRx run (run_async_pithtrain.sh), from what its guards and
episodes already write. For each authorized rollout r, in <run>/steps/rollout-<r>/:

  driver-result.json     the step's verdict: the alignment guard on its group, the optimizer update
                         on every trainer rank, the group it trained on and how many policies
                         behind the trainer that group's tokens were sampled
  rollout-timeline.json  rollout_timeline.py's wall-time breakdown of that group

one_step_driver.py refreshes them while the run goes and once more at the end, whatever the outcome.
A step's group is found from the episode IDs its guard checked (train/group-<g>-episode-<id>).

usage: async_step_results.py <run output dir> --steps N [--ranks 8]
"""
import argparse
import json
from pathlib import Path

from rollout_timeline import group_timeline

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


def step_result(output, rollout_id, ranks):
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
        'extreme_tokens', 'failures', 'per_episode_warnings')}
    episodes = sorted({int(e['episode']) for e in replay.get('episodes', [])})
    traces = {e: sorted((output / 'train').glob(f'group-*-episode-{e}')) for e in episodes}
    groups = sorted({int(p.name.split('-')[1]) for paths in traces.values() for p in paths})
    result.update(episodes=len(episodes), groups=groups)
    # The trainer holds version r + 1 when it trains rollout r (the initial sync is version 1).
    versions = sorted({v for paths in traces.values() for p in paths for v in episode_versions(p)})
    result['policy_versions'] = versions
    result['trainer_version'] = rollout_id + 1
    result['max_staleness'] = rollout_id + 1 - min(versions) if versions else None
    completions = [read_json(directory / f'optimizer-completed-rank-{rank}.json') for rank in range(ranks)]
    states = [c.get('status') if c else None for c in completions]
    result['optimizer'] = {'completed_ranks': states.count('completed'), 'ranks': ranks,
                           'grad_norm': (completions[0] or {}).get('grad_norm'),
                           'pruned_checkpoints': (completions[0] or {}).get('pruned_checkpoints')}
    if replay.get('status') == 'failed' or 'failed' in states:
        result['status'] = 'failed'
    elif replay.get('status') == 'passed' and states.count('completed') == ranks:
        result['status'] = 'passed'
    else:
        result['status'] = 'incomplete'
    if len(groups) == 1:
        try:
            timeline, rows = group_timeline(output, groups[0])
            write_json(directory / 'rollout-timeline.json', {'group': timeline, 'episodes': rows})
            result['timeline'] = {k: timeline[k] for k in (
                'group_wall', 'finished_episodes', 'judge_calls', 'generated_tokens', 'sum', 'median_episode')}
        except Exception as error:  # a timeline is a report, never a verdict
            result['timeline_error'] = repr(error)
    else:
        result['timeline_error'] = f'expected one group per step, found {groups}'
    return result


def summarize(output, steps, ranks):
    """Write driver-result.json for every step that has started; skip steps already final."""
    results = []
    for rollout_id in range(steps):
        path = Path(output) / 'steps' / f'rollout-{rollout_id}' / 'driver-result.json'
        previous = read_json(path)
        if previous and previous.get('status') in FINAL and 'timeline' in previous:
            results.append(previous)
            continue
        result = step_result(output, rollout_id, ranks)
        if result is None:
            break
        write_json(path, result)
        results.append(result)
    return results


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('run')
    parser.add_argument('--steps', type=int, required=True)
    parser.add_argument('--ranks', type=int, default=8)
    args = parser.parse_args()
    for result in summarize(args.run, args.steps, args.ranks):
        print(json.dumps({k: result.get(k) for k in (
            'rollout_id', 'status', 'groups', 'policy_versions', 'max_staleness', 'optimizer')}))


if __name__ == '__main__':
    main()
