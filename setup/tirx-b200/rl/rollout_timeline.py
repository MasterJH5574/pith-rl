"""Reconstruct where a TIRx rollout group spends its wall time, from its retained trace.

Reads only what an episode already writes: SGLang's per-request timestamps in
inference/generation-*.json, and the modification times of the command logs and
evaluation files (written when each step finishes). No instrumentation of the
validated executor is needed.

Per episode the wall time (manifest.json -> episode.json) is split into
  generation   request received -> response sent, per SGLang (queue + prefill + decode)
  tool         sandbox commands (end = command-NNN.sh mtime, start = previous event end)
  cpu_gate     evaluation start -> GPU judge call (CPU safety analysis in a fresh sandbox)
               plus a longer second run that began after that call (retry_after)
  judge_lock   waiting for one of our shared kcoral slots: the client_timing slot_wait_start ->
               slot_acquired of every attempt (.service.json, or .busy.json for a 503). Older
               traces without client_timing fall back to GPU judge call -> request written.
  judge_exec   request written -> service result (kcoral queue + compile + run), less judge_lock
  other        everything else (tokenization, snapshots, bookkeeping)
Group wall time starts at the rollout start (first episode start unless --start is given).

Episodes scored before b200-log1p-evaluation-v7 ended with three rechecks of the winner. One of bytes
already rechecked earlier in the episode reused that triple and sent no judge request, so it left no
evaluation files and adds nothing above. reused_rechecks counts those reused requests (episode.json: tirx_performance_score.rechecks_reused_from); they are not
in judge_calls. pregraded_requests counts the requests a start-kernel episode did not send because the
start kernel's stored grade answered them (start_grade.requests_saved); reused_rechecks leaves those out.

A run of several steps (run_async_pithtrain.sh) holds one or two groups per step: --group G selects
the episodes of train/group-G-episode-*. Without it every episode under train/ counts as one group.
sandbox_nodes counts the sandboxes (tool, CPU gate, judge build) each node ran, from the
placement.json that environment.make_environment writes when sandboxes spread over nodes.

usage: rollout_timeline.py <run output dir containing train/> [--group G] [--start EPOCH] [--json out.json]
"""
import argparse
import json
import os
from pathlib import Path
import re
import statistics
import sys

sys.path.append(str(Path(__file__).resolve().parents[3]))
from examples.tirx_agent.inference_records import reconstruct  # noqa: E402
from examples.tirx_agent.start_grade import PHASE, requests_saved  # noqa: E402


def mtime(path):
    return os.stat(path).st_mtime


def client_timing(directory, attempt):
    """The client-side timestamps of one judge attempt, or None for traces that predate them."""
    for suffix in ('.service.json', '.busy.json'):
        path = directory / (attempt + suffix)
        if path.exists():
            return json.loads(path.read_text()).get('client_timing')
    return None


def union_length(intervals):
    total, end = 0.0, None
    for a, b in sorted(intervals):
        if end is None or a > end:
            total += b - a
            end = b
        elif b > end:
            total += b - end
            end = b
    return total


def retry_after(stem, called):
    """The seconds of the CPU gate's longer second run (and its repeat after a crash) that began after the
    evaluation's first judge call, as with the RL config's gpu_before_cpu_retry."""
    runs = [json.loads(p.read_text()) for p in stem.parent.glob(stem.name + '-escalated*.timing.json')]
    return sum(r['exit_done'] - r['call_start'] for r in runs if 'exit_done' in r and r['call_start'] >= called)


def episode_events(directory):
    events = []
    for _, data in reconstruct(directory, verify=False):
        if 'output' not in data:
            continue  # interrupted request
        meta = data['output']['meta_info']
        start = meta['request_received_ts']
        end = meta.get('response_sent_to_client_ts') or meta['request_finished_ts']
        forward = meta.get('forward_entry_time') or start
        prefilled = meta.get('prefill_finished_time') or forward
        events.append({'kind': 'generation', 'start': start, 'end': end,
            'queue': meta.get('queue_time') or 0.0, 'prefill': max(0.0, prefilled - forward),
            'decode': max(0.0, meta['request_finished_ts'] - prefilled),
            'prompt_tokens': meta['prompt_tokens'], 'cached_tokens': meta.get('cached_tokens') or 0,
            'completion_tokens': meta['completion_tokens'],
            'finish': (meta.get('finish_reason') or {}).get('type')})
    evaluations = directory / 'evaluations'
    gpu = sorted(((mtime(p), p) for p in (evaluations / 'gpu').glob('evaluation-*.py')
                  if re.fullmatch(r'evaluation-\d+\.py', p.name)), key=lambda x: x[0])
    preflights = []
    for path in sorted(evaluations.glob('preflight-*.py')):
        if re.fullmatch(r'preflight-\d+\.py', path.name) and path.with_suffix('.json').exists():
            preflights.append((mtime(path), mtime(path.with_suffix('.json')), path.with_suffix('')))
    # Each judge call belongs to the latest evaluation started by then (mtimes tie at boundaries).
    owner = {}
    for t, p in gpu:
        candidates = [i for i, (a, b, _) in enumerate(preflights) if a <= t <= b]
        if candidates:
            owner.setdefault(max(candidates), []).append((t, p))
    for index, (start, end, stem) in enumerate(preflights):
        calls = owner.get(index, [])
        cpu_gate = (calls[0][0] - start) + retry_after(stem, calls[0][0]) if calls else end - start
        lock = execute = queue = lease_wait = lease_held = 0.0
        for called, stem_py in calls:
            stem = stem_py.with_suffix('')
            # Retries keep their own files; the first request marks the lock acquisition.
            attempts = [stem.name] + [p.name.removesuffix('.request.json') for p in
                                      stem.parent.glob(stem.name + '-retry*.request.json')]
            requests = sorted(mtime(stem.parent / (a + '.request.json')) for a in attempts
                              if (stem.parent / (a + '.request.json')).exists())
            services = sorted(mtime(stem.parent / (a + '.service.json')) for a in attempts
                              if (stem.parent / (a + '.service.json')).exists())
            busy = sorted(mtime(stem.parent / (a + '.busy.json')) for a in attempts
                          if (stem.parent / (a + '.busy.json')).exists())
            timings = [t for t in (client_timing(stem.parent, a) for a in attempts)
                       if t and 'slot_acquired' in t and 'slot_wait_start' in t]
            if requests and timings:
                waited = sum(max(0.0, t['slot_acquired'] - t['slot_wait_start']) for t in timings)
                finished = max(services + busy) if services or busy else end
                lock += waited
                execute += max(0.0, finished - requests[0] - waited)
            elif requests:
                lock += max(0.0, requests[0] - called)
                execute += max(0.0, (services[-1] if services else end) - requests[0])
            # kcoral's own accounting of each attempt: its queue, the exclusive GPU lease wait and hold.
            for a in attempts:
                service = stem.parent / (a + '.service.json')
                if service.exists():
                    result = json.loads(service.read_text())['result']
                    queue += (result.get('queue_ms') or 0) / 1e3
                    lease_wait += (result.get('lease_wait_ms') or 0) / 1e3
                    lease_held += (result.get('lease_held_ms') or 0) / 1e3
        events.append({'kind': 'evaluation', 'start': start, 'end': end, 'cpu_gate': max(0.0, cpu_gate),
            'judge_lock': lock, 'judge_exec': execute, 'gpu_calls': len(calls),
            'kcoral_queue': queue, 'lease_wait': lease_wait, 'lease_held': lease_held})
    command_ends = sorted(mtime(p) for p in (directory / 'commands').glob('command-*.sh'))
    return events, command_ends


def reused_requests(directory):
    """(reused_rechecks, pregraded_requests): the judge requests the final evaluation reused from an earlier
    triple of the episode, and those the start kernel's stored grade answered."""
    path = directory / 'episode.json'
    if not path.exists():
        return 0, 0
    metadata = json.loads(path.read_text()).get('metadata', {})
    reused = (metadata.get('tirx_performance_score') or {}).get('rechecks_reused_from') or {}
    return 0 if reused.get('phase') == PHASE else len(reused.get('requests', [])), requests_saved(metadata)


def analyze_episode(directory):
    events, command_ends = episode_events(directory)
    start = mtime(directory / 'manifest.json')
    end = mtime(directory / 'episode.json') if (directory / 'episode.json').exists() else max(
        [e['end'] for e in events] + command_ends + [start])
    # Gaps between generations and evaluations are sandbox commands when a command finished in
    # them, otherwise bookkeeping. Commands log on completion, so a gap ends at its command.
    tool = other_gaps = 0.0
    cursor = start
    for event in sorted(events, key=lambda e: e['start']) + [{'start': end, 'end': end}]:
        if event['start'] > cursor:
            gap = event['start'] - cursor
            if any(cursor - 0.5 <= c <= event['start'] + 1 for c in command_ends):
                tool += gap
            else:
                other_gaps += gap
        cursor = max(cursor, event['end'])
    generations = [e for e in events if e['kind'] == 'generation']
    evaluations = [e for e in events if e['kind'] == 'evaluation']
    generation = union_length([(e['start'], e['end']) for e in generations])
    reused, pregraded = reused_requests(directory)
    wall = end - start
    summary = {'episode': directory.name, 'start': start, 'end': end, 'wall': wall,
        'turns': len(generations), 'commands': len(command_ends), 'evaluations': len(evaluations),
        'generation': generation,
        'gen_queue': sum(e['queue'] for e in generations),
        'gen_prefill': sum(e['prefill'] for e in generations),
        'gen_decode': sum(e['decode'] for e in generations),
        'prompt_tokens': sum(e['prompt_tokens'] for e in generations),
        'cached_tokens': sum(e['cached_tokens'] for e in generations),
        'completion_tokens': sum(e['completion_tokens'] for e in generations),
        'tool': tool,
        'cpu_gate': sum(e['cpu_gate'] for e in evaluations),
        'judge_lock': sum(e['judge_lock'] for e in evaluations),
        'judge_exec': sum(e['judge_exec'] for e in evaluations),
        'kcoral_queue': sum(e['kcoral_queue'] for e in evaluations),
        'lease_wait': sum(e['lease_wait'] for e in evaluations),
        'lease_held': sum(e['lease_held'] for e in evaluations),
        'judge_calls': sum(e['gpu_calls'] for e in evaluations),
        'reused_rechecks': reused,
        'pregraded_requests': pregraded,
        'finished': (directory / 'episode.json').exists()}
    evaluation = union_length([(e['start'], e['end']) for e in evaluations])
    summary['eval_other'] = evaluation - summary['cpu_gate'] - summary['judge_lock'] - summary['judge_exec']
    summary['other'] = other_gaps
    summary['decode_tok_s'] = summary['completion_tokens'] / summary['gen_decode'] if summary['gen_decode'] else None
    return summary, generations


def concurrency_profile(intervals, start, end):
    """Seconds spent with k requests in flight, k = 0, 1, 2, ..."""
    points = sorted([(a, 1) for a, _ in intervals] + [(b, -1) for _, b in intervals])
    seconds, level, cursor = {}, 0, start
    for t, delta in points:
        t = min(max(t, start), end)
        seconds[level] = seconds.get(level, 0.0) + t - cursor
        cursor, level = t, level + delta
    seconds[level] = seconds.get(level, 0.0) + end - cursor
    return {k: round(v, 1) for k, v in sorted(seconds.items())}


def sandbox_nodes(directories):
    """How many sandboxes of these episodes ran on each node (placement.json), by node."""
    counts = {}
    for directory in directories:
        for path in directory.rglob('placement.json'):
            try:
                node = json.loads(path.read_text())['node']
            except (OSError, ValueError, KeyError):
                continue
            counts[node] = counts.get(node, 0) + 1
    return dict(sorted(counts.items()))


def groups(run):
    """The group indices under <run>/train, in increasing order."""
    names = (p.name.split('-') for p in (Path(run) / 'train').glob('group-*-episode-*'))
    return sorted({int(parts[1]) for parts in names})


def group_timeline(run, group=None, start=None):
    """The group summary and per-episode rows of one group (all of train/ when group is None)."""
    run = Path(run)
    pattern = 'group-*-episode-*' if group is None else f'group-{group}-episode-*'
    episodes, generations, directories = [], [], []
    for directory in sorted((run / 'train').glob(pattern), key=lambda p: int(p.name.rsplit('-', 1)[1])):
        if not (directory / 'manifest.json').exists():
            continue
        summary, events = analyze_episode(directory)
        episodes.append(summary)
        generations += events
        directories.append(directory)
    if not episodes:
        raise ValueError(f'No episodes under {run / "train" / pattern}')
    start = start if start is not None else min(e['start'] for e in episodes)
    end = max(e['end'] for e in episodes)
    for e in episodes:
        e['slot_wait'] = e['start'] - start
    keys = ('wall', 'generation', 'gen_queue', 'gen_prefill', 'gen_decode', 'tool', 'cpu_gate',
            'judge_lock', 'judge_exec', 'kcoral_queue', 'lease_wait', 'lease_held', 'eval_other', 'other',
            'slot_wait')
    slowest = max(episodes, key=lambda e: e['end'])
    decode = [g['completion_tokens'] / g['decode'] for g in generations if g['decode'] > 0.5]
    prefill = [(g['prompt_tokens'] - g['cached_tokens']) / g['prefill'] for g in generations if g['prefill'] > 0.5]
    summary = {'run': str(run), 'group': group, 'episodes': len(episodes), 'group_wall': end - start,
        'finished_episodes': sum(e['finished'] for e in episodes),
        'slowest_episode': {k: (round(v, 1) if isinstance(v, float) else v) for k, v in slowest.items()
                            if k in ('episode',) + keys},
        'judge_calls': sum(e['judge_calls'] for e in episodes),
        'reused_rechecks': sum(e['reused_rechecks'] for e in episodes),
        'pregraded_requests': sum(e['pregraded_requests'] for e in episodes),
        'sandbox_nodes': sandbox_nodes(directories),
        'start': start, 'end': end,
        'sum': {k: round(sum(e[k] for e in episodes), 1) for k in keys},
        'median_episode': {k: round(statistics.median(e[k] for e in episodes), 1) for k in keys},
        'generated_tokens': sum(e['completion_tokens'] for e in episodes),
        'prompt_tokens': sum(e['prompt_tokens'] for e in episodes),
        'cached_tokens': sum(e['cached_tokens'] for e in episodes),
        'requests': len(generations),
        'requests_in_flight_seconds': concurrency_profile(
            [(g['start'], g['end']) for g in generations], start, end),
        'generation_busy_fraction': (union_length([(g['start'], g['end']) for g in generations]) / (end - start)
                                     if end > start else None),
        'median_decode_tok_s_per_request': statistics.median(decode) if decode else None,
        'median_prefill_tok_s': statistics.median(prefill) if prefill else None}
    return summary, episodes


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('run')
    parser.add_argument('--group', type=int, help='One group of a multi-step run (train/group-G-episode-*)')
    parser.add_argument('--start', type=float, help='Rollout start (epoch seconds)')
    parser.add_argument('--json')
    args = parser.parse_args()
    group, episodes = group_timeline(args.run, args.group, args.start)
    print(json.dumps({k: v for k, v in group.items() if k not in ('start', 'end')}, indent=1))
    header = ('episode', 'finished', 'wall', 'slot_wait', 'turns', 'generation', 'gen_prefill', 'gen_decode', 'tool',
              'cpu_gate', 'judge_lock', 'judge_exec', 'kcoral_queue', 'lease_wait', 'lease_held', 'other',
              'completion_tokens', 'decode_tok_s')
    print('\t'.join(header))
    for e in episodes:
        print('\t'.join(e['episode'].rsplit('-', 1)[1] if h == 'episode' else
                        f"{e[h]:.0f}" if isinstance(e[h], float) else str(e[h]) for h in header))
    if args.json:
        Path(args.json).write_text(json.dumps({'group': group, 'episodes': episodes}, indent=1))


if __name__ == '__main__':
    main()
