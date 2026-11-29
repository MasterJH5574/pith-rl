"""Extract compaction points from published rollout-bench episodes for the summary replay bench.

For each sampled first-attempt summary request it saves:
  - window_prefix: the exact prompt token IDs the controller sent to the summary call, minus the ask
    (summary_base + window), checked byte-identical by rebuilding the ask with the arm's own
    Checkpoint (common.ask_ids) and comparing prompt == window_prefix + ask;
  - window_text: the decoded replaced window (the source a summary must be faithful to);
  - the recorded production summary, the episode state at the point (kernel.py written, evaluations,
    last check), the previous landed note, and the next 3 turns after the resume.

usage (a cpuonly step; never on a login node):
  srun -p cpuonly -A ci --cpus-per-task=8 --mem=32G --time=60 \
    <venv>/bin/python extract.py --runs <rollout-bench dir> --out <dir> [--total 300]
"""
import argparse
import collections
import gzip
import json
import os
from pathlib import Path
import random
import re
import sys
from multiprocessing import Pool

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import C, ask_ids, base_length, checkpoint_for  # noqa: E402

# (arm, task or '*') -> points per run directory. 12k fixes is the baseline arm, so it gets most.
QUOTA = {('fixes', '*'): 25, ('fixes6k', '*'): 20, ('base6k', '*'): 12, ('factsfix', 'gdn_decode'): 10,
         ('factsfix', 'attention'): 10}
BASE_RUNS = {'4171480.0-v11-base-attention': 10, '4165892.223-v11-base-add_rmsnorm': 10,
             '4123167.603-v11-base-silu_and_mul': 10}
MODEL = '/mnt/weka/shrd/ci/haok/pith-rl/tirx-rl-integration/workspace/models/Qwen3.8-27B'
TOKENIZER = None


def tokenizer():
    global TOKENIZER
    if TOKENIZER is None:
        from transformers import AutoTokenizer
        TOKENIZER = AutoTokenizer.from_pretrained(MODEL)
    return TOKENIZER


def quota(name):
    if name in BASE_RUNS:
        return BASE_RUNS[name]
    parts = name.split('-v11-', 1)[1].split('-', 1)
    arm, task = parts[0], parts[1]
    return QUOTA.get((arm, task), QUOTA.get((arm, '*'), 0))


def clip(text, limit):
    text = str(text)
    return text if len(text) <= limit else text[:limit // 2] + f' [... {len(text) - limit} chars ...] ' + text[-limit // 2:]


def candidates(run, episode_dir):
    """[(episode, segment index, summary order j, attempt index)] of first-attempt summary requests."""
    data = json.loads((episode_dir / 'episode.json').read_text())
    segments = data['metadata'].get('tirx_closed_segments') or []
    found, attempts, j = [], 0, 0
    for s, segment in enumerate(segments):
        if segment['kind'] != 'execution':
            continue
        records = []
        for t in range(s + 1, len(segments)):
            if segments[t]['kind'] != 'summary':
                break
            records.append(t)
        if not records:
            continue
        first = segments[records[0]]
        if first.get('rewrite') or not first.get('response_length'):
            attempts += 1
            continue
        found.append((records[0], j, attempts))
        attempts += 1
        j += 1
    return data, found


def turn(event):
    text = event.get('assistant_text') or ''
    think, _, after = text.rpartition('</think>') if '</think>' in text else ('', '', text)
    action = event.get('action')
    observation = C._body(event)
    return {'thinking_tail': clip(think[-1500:], 1500), 'content': clip(after, 1500),
            'action': clip(json.dumps(action), 600) if action else None,
            'observation': clip(json.dumps(observation), 800) if observation else None,
            'turn_cut': bool(event.get('turn_cut'))}


def point(run, arm, task, config, sampling, episode, data, segment_index, j, attempt):
    tok = tokenizer()
    meta = data['metadata']
    segments = meta['tirx_closed_segments']
    record = segments[segment_index]
    tokens, length = record['tokens'], record['response_length']
    prompt = tokens[:len(tokens) - length]
    checkpoint = checkpoint_for(config, attempt)
    ask = ask_ids(tok, checkpoint.request(), checkpoint.thinking)
    identical = prompt[-len(ask):] == ask
    window_prefix = prompt[:-len(ask)] if identical else None
    base = base_length(tok, prompt)
    events = meta.get('tirx_events') or []
    # Events after the resume carry a context_segment past this compaction's records.
    resume = next((k for k, e in enumerate(events) if (e.get('costs') or {}).get('context_segment', 0) > segment_index),
                  len(events))
    before = events[:resume]
    check = C._last_check({'tirx_events': before, 'tirx_candidates': meta.get('tirx_candidates', [])})
    kernel_written = any(e.get('artifact_sha256') for e in before)
    evaluations = sum(1 for e in before if (e.get('action') or {}).get('name') == 'evaluate')
    # The previous landed note: the controller's record (fixes arms) or the previous landed summary.
    previous = None
    compactions = meta.get('tirx_compactions')
    if compactions is not None and attempt > 0 and attempt - 1 < len(compactions):
        prior = compactions[attempt - 1]
        previous = prior.get('note') if prior.get('landed') else None
    elif compactions is None:
        prior = [r for r in segments[:segment_index] if r['kind'] == 'summary' and r.get('landed')]
        previous = prior[-1]['note'] if prior else None
    window_tokens = prompt[base:len(prompt) - len(ask)] if identical else prompt[base:]
    return {
        'id': f'{run}/e{episode}/j{j}', 'run': run, 'arm': arm, 'task': task, 'episode': episode, 'j': j,
        'attempt_index': attempt, 'segment_index': segment_index,
        'turn_cap': config.get('turn_generation_tokens'), 'config': config, 'sampling': sampling,
        'identical': identical, 'prompt_tokens': len(prompt), 'base_tokens': base,
        'window_prefix': window_prefix,
        'task_text': tok.decode(prompt[:base]),
        'window_text': tok.decode(window_tokens),
        'recorded': {'note': record.get('note'), 'raw_note': record.get('raw_note'),
                     'finish_reason': record.get('finish_reason'), 'response_length': length,
                     'think_tokens': record.get('think_tokens'), 'landed': record.get('landed')},
        'previous_note': previous,
        'state': {'kernel_written': kernel_written, 'evaluations': evaluations, 'turns_before': len(before),
                  'last_check': list(check) if check else None},
        'next_turns': [turn(e) for e in events[resume:resume + 3]],
        'episode_outcome': {'reward': data.get('reward'), 'termination': meta.get('tirx_termination')},
    }


def run_dir(args):
    root, name, total_seed = args
    run = Path(root) / name
    n = quota(name)
    arm_info = json.loads((run / 'arm.json').read_text())
    episodes = sorted(run.glob('train/group-*-episode-*'), key=lambda p: int(p.name.rsplit('-', 1)[1]))
    pool, loaded = [], {}
    for path in episodes:
        episode = int(path.name.rsplit('-', 1)[1])
        try:
            data, found = candidates(name, path)
        except Exception as error:  # an unreadable episode is skipped, not fatal
            print(f'{name} e{episode}: {error!r}', flush=True)
            continue
        loaded[episode] = (path, found)
        pool += [(episode, s, j, a) for s, j, a in found]
        del data
    rng = random.Random(f'{total_seed}:{name}')
    buckets = collections.defaultdict(list)
    for item in pool:
        j = item[2]
        buckets[0 if j == 0 else 1 if j <= 2 else 2 if j <= 5 else 3].append(item)
    picked = []
    for key in sorted(buckets):
        rng.shuffle(buckets[key])
    # Round-robin over j buckets, preferring episodes not yet picked.
    while len(picked) < n and any(buckets.values()):
        for key in sorted(buckets):
            if len(picked) >= n or not buckets[key]:
                continue
            used = collections.Counter(p[0] for p in picked)
            buckets[key].sort(key=lambda item: used[item[0]])
            picked.append(buckets[key].pop(0))
    out = []
    by_episode = collections.defaultdict(list)
    for item in picked:
        by_episode[item[0]].append(item)
    for episode, items in sorted(by_episode.items()):
        path = loaded[episode][0]
        data = json.loads((path / 'episode.json').read_text())
        manifest = json.loads((path / 'manifest.json').read_text())
        for _, s, j, a in items:
            out.append(point(name, arm_info['arm'], arm_info['task'], manifest['config'], manifest['sampling'],
                             episode, data, s, j, a))
    return name, len(pool), out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--runs', default=os.path.expanduser('~/pith-rl/image-v11-checkout/workspace/rollout-bench'))
    parser.add_argument('--out', required=True)
    parser.add_argument('--seed', default='0')
    parser.add_argument('--workers', type=int, default=8)
    args = parser.parse_args()
    names = [d for d in sorted(os.listdir(args.runs))
             if (Path(args.runs) / d / 'bench-result.json').exists() and '-v11-' in d and quota(d) > 0
             and not d.startswith('4171117')]
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    points, summary = [], {}
    with Pool(args.workers) as pool:
        for name, available, rows in pool.imap_unordered(run_dir, [(args.runs, n, args.seed) for n in names]):
            summary[name] = {'available': available, 'picked': len(rows),
                             'identical': sum(r['identical'] for r in rows)}
            print(name, summary[name], flush=True)
            points += rows
    points.sort(key=lambda r: r['id'])
    with gzip.open(out / 'points.jsonl.gz', 'wt') as f:
        for row in points:
            f.write(json.dumps(row) + '\n')
    with open(out / 'points-meta.jsonl', 'w') as f:
        for row in points:
            f.write(json.dumps({k: v for k, v in row.items() if k not in ('window_prefix', 'window_text', 'task_text',
                                                                          'config')}) + '\n')
    (out / 'extract-summary.json').write_text(json.dumps(summary, indent=2))
    print('points', len(points), 'identical', sum(r['identical'] for r in points), flush=True)


if __name__ == '__main__':
    main()
