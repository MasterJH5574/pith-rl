"""Replay the long-context compaction switches on recorded episodes.

Usage: python compaction_replay.py COMPACTION_PY TOKENIZER_JSON OUT_DIR RUN_DIR [RUN_DIR ...]

COMPACTION_PY is examples/tirx_agent/compaction.py in the checkout under test (loaded with the modules it
imports and setup/tirx-b200/check_record.py, without the rest of the package); TOKENIZER_JSON the model's tokenizer.json. Each RUN_DIR is a
rollout-bench run directory with train/*/episode.json. Writes OUT_DIR/replay.jsonl (one row per
episode) and prints the summary tables. Three checks, each against the recorded episode:

1. state_record v2 at every recorded compaction: built from the events and candidates up to that
   compaction and the kernel.py digest the v1 record saw, its last evaluate result, kernel-changed
   flag and best candidate are compared with values computed independently from the raw events and
   candidate reports, and its size with the 600-token limit.
2. The trigger and the skip on the episode's uncompacted trajectory: the window the episode would
   have had without any compaction (prompt plus every sampled and observation token, summaries
   excluded) after each exchange, with the generated tokens left. The old policy (0.8, tail bound),
   0.95 with compaction_fit_summary alone, and the new one (also compaction_skip) each decide, with the real
   Checkpoint.trigger and Checkpoint.skip_reason, where they would first compact, the summary room
   there, and whether a skipped episode would have reached the context limit.
3. The kept tail at every recorded triggered compaction: the recorded window is split into its
   exchanges, kept_tail runs with the new limits, and the resumed window (the recorded one with
   the new tail, the v2 record and the largest kernel reattach in place of the old ones) must stay
   below the new trigger and the window it replaces.
"""
import glob
import importlib.util
import json
import os
import re
import statistics
import sys
import types
from multiprocessing import Pool

OLD = dict(trigger_fraction=.8, turn_tokens=6144, tail_bound=True, retry=True, summary_tokens=4096,
           max_compactions=8, state=True)
NEW_TAIL = dict(tail_tokens=24576, last_exchange_tokens=12288, tail_exchanges=16)
NEW = dict(OLD, trigger_fraction=.95, fit_summary=True, skip=True, reasoning='empty', state_record='v2',
           reattach='kernel', reattach_tokens=12288, **NEW_TAIL)
TOOLS = ['run_command', 'edit_file', 'evaluate', 'submit']
STATE_LINE = re.compile(r'Turns used: (\d+) of (\d+)\. Generated tokens left: (\d+) of (\d+)\.')
KERNEL_LINE = re.compile(r'/workspace/kernel\.py: (?:\d+ bytes, \d+ lines, )?sha256 ([0-9a-f]{16})')

compaction = None
tokenizer = None


class Tokenizer:
    """compaction.py's tokenizer interface over a tokenizers.Tokenizer."""
    def __init__(self, path):
        from tokenizers import Tokenizer as Fast
        self.fast = Fast.from_file(path)

    def encode(self, text, add_special_tokens=False):
        return self.fast.encode(text, add_special_tokens=add_special_tokens).ids

    def decode(self, ids, skip_special_tokens=False):
        return self.fast.decode(list(ids), skip_special_tokens=skip_special_tokens)


def setup(compaction_py, tokenizer_json):
    global compaction, tokenizer
    # A package of its own for the modules beside it that it imports; the package's __init__ does not run.
    package = types.ModuleType('agent_under_test')
    package.__path__ = [os.path.dirname(os.path.abspath(compaction_py))]
    sys.modules[package.__name__] = package
    spec = importlib.util.spec_from_file_location('agent_under_test.compaction', compaction_py)
    compaction = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(compaction)
    tokenizer = Tokenizer(tokenizer_json)


def checkpoint(options):
    return compaction.Checkpoint(**options)


def body(event):
    observation = event.get('observation')
    if isinstance(observation, dict) and ('episode_progress' in observation or set(observation) == {'tool_result'}):
        observation = observation.get('tool_result')
    return observation if isinstance(observation, dict) else {}


def calls(event):
    return [event] + list(event.get('parallel_calls') or [])


# 1. The verified record.

def check_records(metadata):
    rows = []
    events, candidates = metadata.get('tirx_events') or [], metadata.get('tirx_candidates') or []
    for record in metadata.get('tirx_compactions') or []:
        state = record.get('state') or ''
        line = STATE_LINE.search(state)
        if not line:
            continue
        used, total, left, budget = map(int, line.groups())
        seen = events[:used]
        # Independently: the last evaluate body, walking forward.
        last, last_turn = None, None
        for turn, event in enumerate(seen, 1):
            for call in calls(event):
                if (call.get('action') or {}).get('name') == 'evaluate' and body(call):
                    last, last_turn = body(call), turn
        numbers = [b.get('candidate') for e in seen for c in calls(e) if (c.get('action') or {}).get('name') == 'evaluate'
                   for b in [body(c)] if isinstance(b.get('candidate'), int)]
        known = candidates[:max(numbers)] if numbers else []
        passing = [c for c in known if (c.get('report') or {}).get('correct') and (c['report']).get('eligible', True)]
        best = min(passing, key=lambda c: float(c['report']['latency_ms']))['id'] if passing else None
        match = KERNEL_LINE.search(state)
        prefix = match.group(1) if match else None
        evaluated = None
        if last is not None and isinstance(last.get('candidate'), int) and last['candidate'] <= len(candidates):
            evaluated = candidates[last['candidate'] - 1].get('sha256')
        digest = evaluated if (prefix and evaluated and evaluated[:16] == prefix) else prefix
        text = compaction.verified_record(
            {'tirx_events': seen, 'tirx_candidates': known}, None, digest=digest, tools=TOOLS, turns_used=used,
            turns_total=total, generated_left=left, generated_total=budget, compactions_used=record.get('attempt', 1),
            compactions_total=8, tokenizer=tokenizer)
        problems = []
        if last is None:
            if 'evaluate: not called yet' not in text:
                problems.append('evaluate missing')
        else:
            if f'Last evaluate result (turn {last_turn}): ' not in text:
                problems.append('last evaluate turn')
            shown = json.loads(text.split(f'Last evaluate result (turn {last_turn}): ', 1)[1].split('\n', 1)[0]) \
                if f'Last evaluate result (turn {last_turn}): ' in text else {}
            for key in ('candidate', 'status', 'stage', 'latency_ms', 'speedup'):
                if shown.get(key) != last.get(key):
                    problems.append(f'last evaluate {key}')
            if evaluated and prefix:
                expected = 'is unchanged since then' if evaluated[:16] == prefix else 'has changed since then'
                if expected not in text:
                    problems.append('changed flag')
            if best is not None and f'Best passing candidate so far: candidate {best} ' not in text \
                    and f'Best passing candidate so far: candidate {best}.' not in text:
                problems.append('best candidate')
            if best is None and not any(said in text for said in ('none has passed yet', 'none is scored as correct yet')):
                problems.append('no best')
        if 'Tools available in this episode: run_command, edit_file, evaluate, submit.' not in text:
            problems.append('tools')
        size = len(tokenizer.encode(text))
        if size > compaction.STATE_TOKENS:
            problems.append('size')
        note = record.get('note') or ''
        v1_check = re.search(r'Last check result \(turn \d+, (\w+)\)', state)
        rows.append({'attempt': record.get('attempt'), 'turn': used, 'problems': problems, 'tokens': size,
                     'v1_tokens': len(tokenizer.encode(state)), 'v1_check': v1_check.group(1) if v1_check else None,
                     'v1_check_not_evaluate': bool(v1_check and v1_check.group(1) != 'evaluate'),
                     'changed': None if not (evaluated and prefix) else evaluated[:16] != prefix,
                     'note_denies_evaluate': bool(re.search(r'no\s+[`"\']?evaluate[`"\']?\s+(?:tool\s+)?(?:is\s+)?available',
                                                            note, re.I)),
                     'note_unfixed_and_fixed': bool(re.search(r'not (?:yet )?fixed', note, re.I)
                                                    and re.search(r'fixed but untested|untested', note, re.I))})
    return rows


# 2. The trigger and the skip on the uncompacted trajectory.

def trajectory(metadata):
    """[(window after the exchange, generated, observed)] of each turn without any compaction: the
    window is the first prompt plus every sampled and observation token so far, summaries excluded."""
    generations = metadata.get('tirx_generations') or []
    if not generations:
        return [], 0, 0
    summaries, total = {}, 0
    for index, segment in enumerate(metadata.get('tirx_closed_segments') or []):
        if segment.get('kind') == 'summary':
            total += segment.get('response_length') or 0
        summaries[index + 1] = total
    prompt = generations[0]['prompt_tokens']
    # Records are in order; a turn's chunks share its model_turn. The optimization phase numbers its
    # turns from 1 again, so a turn is a run of records, not a model_turn value.
    ordered, previous = [], None
    for g in generations:
        spent = summaries.get(g['context_segment'], 0) if g['context_segment'] else 0
        key = (g['model_turn'], g['context_segment'])
        value = (g['generated_tokens'] - spent, g['tool_tokens'], g)
        if key == previous:
            ordered[-1] = value
        else:
            ordered.append(value)
        previous = key
    points, checked, matched = [], 0, 0
    for (generated, _, _), (_, observed, record) in zip(ordered, ordered[1:]):
        points.append((prompt + generated + observed, generated, observed))
        if record['context_segment'] == 0:
            # Before any compaction the real window is the uncompacted one: check the reconstruction.
            checked += 1
            matched += prompt + generated + observed == record['active_context_tokens'] - record['chunk_tokens']
    # The last turn's observation is unknown (the episode ended): leave it out.
    return points, checked, matched


def simulate(points, options, context, budget):
    """The first exchange where this policy compacts, the skips before it, and whether the window
    reached the context limit while skipping."""
    policy = checkpoint(options)
    trigger = policy.trigger(context)
    skips, reasons = 0, {}
    for turn, (window, generated, observed) in enumerate(points, 1):
        if window >= context:
            return {'compacts': False, 'context_limit': True, 'turn': turn, 'skips': skips, 'reasons': reasons}
        if window < trigger:
            continue
        left = budget - generated
        if getattr(policy, 'skip', False):
            reason, _ = policy.skip_reason(window, left, context, generated, observed)
            if reason:
                skips += 1
                reasons[reason] = reasons.get(reason, 0) + 1
                continue
        room = context - window
        return {'compacts': True, 'turn': turn, 'window': window, 'generated_left': left, 'skips': skips,
                'reasons': reasons, 'summary_room': room, 'room_ok': room >= policy.summary_room,
                'context_limit': False}
    return {'compacts': False, 'context_limit': False, 'skips': skips, 'reasons': reasons,
            'peak': max((p[0] for p in points), default=0)}


# 3. The kept tail.

def exchanges(window):
    """[(ids, sampled count)] of the window's exchanges: each starts after an assistant generation
    prompt (its '<think>\\n' included, as the template opens a thinking turn) and ends after the next."""
    header = tokenizer.encode('<|im_start|>assistant\n')
    think = tokenizer.encode('<think>\n')
    end = tokenizer.encode('<|im_end|>')[0]
    starts, n = [], len(header)
    for i in range(len(window) - n + 1):
        if window[i] == header[0] and window[i:i + n] == header:
            start = i + n
            starts.append(start + len(think) if window[start:start + len(think)] == think else start)
    parts = []
    for a, b in zip(starts, starts[1:] + [len(window)]):
        if b > a:
            ids = window[a:b]
            generated = ids.index(end) + 1 if end in ids else len(ids)
            parts.append((ids, generated))
    return parts


def kept(options, parts):
    policy = checkpoint(options)
    recent = parts[-policy.tail_exchanges:]
    policy.tail = [ids for ids, _ in recent]
    policy.tail_generated = [g for _, g in recent]
    tail = policy.kept_tail(tokenizer)
    return sum(map(len, tail)), len(tail), policy.reasoning_dropped


def check_tails(metadata, context):
    rows = []
    segments = metadata.get('tirx_closed_segments') or []
    records = metadata.get('tirx_compactions') or []
    executions = [s for s in segments if s.get('kind') == 'execution']
    new = checkpoint(NEW)
    trigger = new.trigger(context)
    for record, segment in zip(records, executions):
        window = segment.get('tokens') or []
        if not window or not record.get('landed') or record.get('fallback'):
            continue
        parts = exchanges(window)
        if not parts:
            continue
        old_tail, old_count, _ = kept(OLD, parts)
        new_tail, new_count, dropped = kept(NEW, parts)
        old_state = len(tokenizer.encode(record.get('state') or ''))
        base = record['resume_tokens'] - old_tail - old_state + compaction.STATE_TOKENS + new_tail + 40
        reattach = max(0, min(new.reattach_tokens, (int(trigger) - base) // 2, (len(window) - base) // 2))
        resume = base + reattach
        rows.append({'window': len(window), 'forced': len(window) < OLD['trigger_fraction'] * context - 7000,
                     'old_tail': old_tail, 'old_count': old_count, 'recorded_count': record.get('tail_exchanges'),
                     'new_tail': new_tail, 'new_count': new_count, 'reasoning_dropped': dropped,
                     'resume_old': record['resume_tokens'], 'resume_new': resume, 'reattach_room': reattach,
                     'fits': resume < trigger and resume < len(window)})
    return rows


def episode(path):
    try:
        with open(path) as stream:
            data = json.load(stream)
    except Exception as exc:  # noqa: BLE001
        return {'path': path, 'error': repr(exc)}
    metadata = data.get('metadata') or {}
    run = path.split('/')[-4]
    context = 262144 if 'lc256' in run else 131072
    states = [STATE_LINE.search(r.get('state') or '') for r in metadata.get('tirx_compactions') or []]
    budget = next((int(m.group(4)) for m in states if m), 163840 if ('lc128b' in run or 'lc256' in run) else 98304)
    points, checked, matched = trajectory(metadata)
    return {'path': path, 'run': run, 'context': context, 'budget': budget,
            'trajectory_checked': checked, 'trajectory_matched': matched,
            'termination': metadata.get('tirx_termination'), 'reward': data.get('reward'),
            'recorded_compactions': len(metadata.get('tirx_compactions') or []),
            'records': check_records(metadata),
            'old': simulate(points, OLD, context, budget), 'new': simulate(points, NEW, context, budget),
            'late': simulate(points, dict(NEW, skip=False), context, budget),
            'tails': check_tails(metadata, context)}


def main():
    compaction_py, tokenizer_json, out = sys.argv[1:4]
    paths = sorted(p for d in sys.argv[4:] for p in glob.glob(os.path.join(d, 'train', '*', 'episode.json')))
    with Pool(int(os.environ.get('REPLAY_PROCESSES', '8')), initializer=setup,
              initargs=(compaction_py, tokenizer_json)) as pool:
        rows = pool.map(episode, paths, chunksize=1)
    setup(compaction_py, tokenizer_json)
    os.makedirs(out, exist_ok=True)
    with open(os.path.join(out, 'replay.jsonl'), 'w') as stream:
        for row in rows:
            stream.write(json.dumps(row) + '\n')
    report(rows)


def report(rows):
    rows = [r for r in rows if 'error' not in r]
    groups = {}
    for r in rows:
        key = ('128K' if r['context'] == 131072 else '256K') + (' b' if r['budget'] == 163840 else '')
        groups.setdefault(key, []).append(r)
    print('## 1. state_record v2 at the recorded compactions')
    records = [x for r in rows for x in r['records']]
    problems = {}
    for x in records:
        for p in x['problems']:
            problems[p] = problems.get(p, 0) + 1
    print(f"records {len(records)}; with a problem {sum(1 for x in records if x['problems'])}; problems {problems}")
    print(f"tokens p50/max {statistics.median([x['tokens'] for x in records]):.0f}/{max(x['tokens'] for x in records)} "
          f"(v1 p50 {statistics.median([x['v1_tokens'] for x in records]):.0f}); v1 last check was not an evaluate: "
          f"{sum(x['v1_check_not_evaluate'] for x in records)}; kernel changed since its last evaluation: "
          f"{sum(1 for x in records if x['changed'])} of {sum(1 for x in records if x['changed'] is not None)}")
    print(f"notes denying evaluate: {sum(x['note_denies_evaluate'] for x in records)}; notes with both 'not fixed' "
          f"and 'untested': {sum(x['note_unfixed_and_fixed'] for x in records)}")
    print()
    print('## 2. Trigger and skip on the uncompacted trajectory (forced compaction off)')
    print(f"reconstructed windows equal to the recorded ones before the first compaction: "
          f"{sum(r['trajectory_matched'] for r in rows)} of {sum(r['trajectory_checked'] for r in rows)}")
    print('group | eps | old: compacts | 0.95+fit without skip: compacts | new: compacts | new: skipped to the '
          'end | new: context limit while skipping | avoided (old compacts, new ends without) | new: summary '
          'room ok | new: compact turn p50 (old) | skips budget/fits')
    for key, group in sorted(groups.items()):
        old = [r['old'] for r in group]
        new = [r['new'] for r in group]
        skipped_end = sum(1 for n in new if not n['compacts'] and not n['context_limit'] and n['skips'])
        avoided = sum(o['compacts'] and not n['compacts'] and not n['context_limit'] for o, n in zip(old, new))
        budget = sum(n['reasons'].get('budget', 0) > 0 for n in new)
        fits = sum(n['reasons'].get('fits', 0) > 0 for n in new)
        turns = [n['turn'] for n in new if n['compacts']]
        old_turns = [o['turn'] for o in old if o['compacts']]
        print(f"{key} | {len(group)} | {sum(o['compacts'] for o in old)} | "
              f"{sum(r['late']['compacts'] for r in group)} | {sum(n['compacts'] for n in new)} | "
              f"{skipped_end} | {sum(n['context_limit'] for n in new)} | {avoided} | "
              f"{sum(n.get('room_ok', False) for n in new)}/{sum(n['compacts'] for n in new)} | "
              f"{statistics.median(turns) if turns else '-'} ({statistics.median(old_turns) if old_turns else '-'}) | "
              f"{budget}/{fits}")
    print()
    print('## 3. Kept tail at the recorded landed compactions (new: tail 24576, last 12288, 16 exchanges)')
    print('group | n | recorded tail count = old replay | old tail p50 | new tail p50 [max] | new exchanges p50 | '
          'last exchange reasoning dropped | resume old p50 -> new p50 [max] | fits below the new trigger')
    for key, group in sorted(groups.items()):
        tails = [t for r in group for t in r['tails']]
        if not tails:
            continue
        same = sum(t['old_count'] == t['recorded_count'] for t in tails)
        print(f"{key} | {len(tails)} | {same}/{len(tails)} | {statistics.median([t['old_tail'] for t in tails]):.0f} | "
              f"{statistics.median([t['new_tail'] for t in tails]):.0f} [{max(t['new_tail'] for t in tails)}] | "
              f"{statistics.median([t['new_count'] for t in tails]):.0f} | {sum(t['reasoning_dropped'] for t in tails)} | "
              f"{statistics.median([t['resume_old'] for t in tails]):.0f} -> "
              f"{statistics.median([t['resume_new'] for t in tails]):.0f} [{max(t['resume_new'] for t in tails)}] | "
              f"{sum(t['fits'] for t in tails)}/{len(tails)}")


if __name__ == '__main__':
    main()
