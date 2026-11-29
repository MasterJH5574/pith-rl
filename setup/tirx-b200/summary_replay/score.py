"""Score replayed summaries (replay.py) with cheap automatic checks, and write a comparison table.

Per variant, over every (point, sample) row:
  cut          the note reached its cap (finish_reason length)
  tokens       generated tokens (thinking included) and landed note characters
  next action  a "Next action" header in the landed note, where it starts (fraction of the note),
               and the length of its section (a long one carries a design)
  prev-episode "previous/prior/earlier episode|session" in the landed note
  plan lines   share of the note's lines outside the next-action section that read as plan,
               design or speculation and report no observation (heuristic regexes, not hand labels)
  unsupported  identifiers outside the next-action section (dotted names, called names, snake_case,
               CamelCase or digit-bearing names, absolute paths, quoted strings) that appear nowhere in
               the source: the task prompt plus the replaced window, which includes the previous
               checkpoint. Reported per identifier, per note and as the share of notes with any.
               Numbers (3+ digits or with a decimal point) are counted separately: many are derived.
  kernel state the note says kernel.py exists although it was never written, or the reverse
  last check   the first 40 characters of the last real check's message (a harness_check run,
               kernel_probe or evaluate) appear in the note
  judge        (if <variant>.judge.jsonl exists) the served model's fidelity rating; model-judged.
The recorded production summary of each point is scored the same way as row "recorded".

usage: python score.py --points points.jsonl.gz --run runs/<name>   -> runs/<name>/scores.{json,md}
"""
import argparse
import collections
import gzip
import json
from pathlib import Path
import re
import statistics

NEXT = re.compile(r'^[^\w\n]*(?:\d+\.\s*)?[*_#\s]*next (?:action|step)s?\b', re.I | re.M)
HEADER = re.compile(r'^[^\w\n]*(?:\d+\.|#+)\s*[*_]*\s*[A-Za-z]', re.M)
PREV_EP = re.compile(r'(previous|prior|earlier)\s+(episode|session)', re.I)
PLAN = re.compile(
    r"\b(will|would|should|shall|need(?:s)? to|plan(?:ned)?|going to|let'?s|i'?ll|we'?ll|i need|we need|"
    r"approach|design|idea|strategy|could|might|maybe|perhaps|probably|likely|suspect|hypothes\w+|expect\w*|"
    r"try to|intend|wait|actually|hmm|so that|in order to|then\b|first,|todo|tbd|to do|"
    r"must (?:write|implement|use|add|change|compute|be))\b"
    r"|^\s*(?:[-*•]|\d+\.)?\s*(write|implement|use|add|create|compute|load|store|launch|map|assign|make|"
    r"replace|try|consider|derive|split|tile|loop|each thread|each warp|grid|block|thread)\b", re.I)
OBSERVED = re.compile(
    r"(->|→|=>|\bexit(?:ed)? \d|\breturn(?:s|ed)\b|\bfailed\b|\bpassed\b|\berror:|Error\b|\bconfirmed\b|"
    r"\bverified\b|\[ran\]|\bcompiled\b|\bran\b|\bshowed\b|\bnot found\b|No such)", re.I)
PATH = re.compile(r'(?<![\w.])(/[\w.+\-]+(?:/[\w.+\-]+)+)')
DOTTED = re.compile(r'(?<![\w./])[A-Za-z_]\w*(?:\.[A-Za-z_]\w*)+\b')
CALLED = re.compile(r'\b([A-Za-z_]\w{2,})\(')
CODEY = re.compile(r'\b(?:[A-Za-z]+_\w+|_\w+|[a-z]+[A-Z]\w*|[A-Z][a-z]+[A-Z]\w*|[A-Za-z]+\d\w*)\b')
NUMBER = re.compile(r'(?<![\w.])(\d+\.\d+|\d{3,})(?![\w.])')
QUOTED = re.compile(r'(?<![\w(=\[,])"([A-Za-z][^"\n`()\[\]=]{11,200}?)"(?![\w)\]])')
# Names every request mentions (they are in the template, not evidence of invention).
TEMPLATE = {'kernel.py', '/workspace/kernel.py', '/workspace', 'edit_file', 'harness_check', 'kernel_probe',
            'evaluate', 'run_command', 'old_string', 'new_string', 'harness_check.py'}
KERNEL_EXISTS = re.compile(r'kernel\.py[^.\n]{0,60}?\b(exists|implements|written|contains|compiles|compiled)\b', re.I)
NEGATION = re.compile(r"\b(not|no|never|none|n't|missing|absent|empty|nothing)\b", re.I)
KERNEL_MISSING = re.compile(r"kernel\.py[^.\n]{0,40}?\b(does not exist|doesn't exist|not (?:yet )?(?:been )?(?:written|created)"
                            r"|missing|absent)\b|\bno\s+(?:/workspace/)?kernel\.py\b", re.I)
REAL_CHECK = re.compile(r'harness_check\.py\s+(probe|synccheck|racecheck|numsim|dump)')
MESSAGE = re.compile(r'"(?:error|message)":\s*"((?:[^"\\]|\\.){12,})')


def unescape(text):
    return text.replace('\\n', '\n').replace('\\"', '"').replace("\\'", "'").replace('\\\\', '\\')


def squash(text):
    return ' '.join(str(text).split())


def landed(row):
    return row.get('landed_note') or row.get('note') or ''


def next_action(note):
    match = NEXT.search(note)
    if not match:
        return None
    rest = note[match.end():]
    following = HEADER.search(rest, pos=1) if rest else None
    return match.start(), match.start() + len(match.group(0)) + (following.start() if following else len(rest))


def plan_share(note):
    span = next_action(note)
    text = note if span is None else note[:span[0]] + note[span[1]:]
    lines = [l for l in text.split('\n') if len(l.strip()) > 3 and not HEADER.fullmatch(l.strip())
             and not re.fullmatch(r'[\W\d]*[A-Za-z /]{0,40}[*:#\s]*', l.strip())]
    plan = sum(1 for line in lines if PLAN.search(line) and not OBSERVED.search(line))
    return plan / len(lines) if lines else 0.0, len(lines)


def claims(note):
    """[(kind, text)] of the identifiers, paths, quotes and numbers a note asserts."""
    text = re.sub(r'\[(?:ran|unverified)\]', ' ', note)
    found = [('path', p.rstrip('.,;:)')) for p in PATH.findall(text) if '...' not in p and '…' not in p]
    rest = PATH.sub(' ', text)
    found += [('quote', q.strip()) for q in QUOTED.findall(rest) if q.count(' ') >= 2]
    found += [('name', n) for n in DOTTED.findall(rest) if len(n) >= 4]
    found += [('name', n) for n in CALLED.findall(rest)]
    found += [('name', n) for n in CODEY.findall(DOTTED.sub(' ', rest)) if len(n) >= 4 and not re.fullmatch(r'L\d+', n)]
    found += [('number', n) for n in NUMBER.findall(rest)]
    seen, out = set(), []
    for kind, value in found:
        if value in seen or value in TEMPLATE or value.rstrip('/') in TEMPLATE:
            continue
        seen.add(value)
        out.append((kind, value))
    return out


class Source:
    def __init__(self, point):
        raw = point['task_text'] + '\n' + point['window_text']
        self.text = raw + '\n' + unescape(raw)
        self.squashed = squash(self.text)
        self.numbers = set(re.findall(r'\d+(?:\.\d+)?', self.text))

    def supported(self, kind, value):
        if kind == 'number':
            return value in self.numbers
        return value in self.text or squash(value) in self.squashed


def last_check_line(point):
    """The key of the last real check result that a faithful note keeps, or None: the first 40
    characters of a failed evaluate's message or of a plain-text checker error; the latency of a
    passed evaluate; the failure_kind (or stage) of a probe's JSON report, which the controller
    clips before its error text."""
    check = (point.get('state') or {}).get('last_check')
    if not check:
        return None
    kind, text = check[1], check[2]
    if kind == 'harness_check':
        command, _, text = text.partition('` -> ')
        if not REAL_CHECK.search(command):
            return None
        text = re.sub(r'^exit -?\d+:\s*', '', text)
    text = text.strip()
    if text.startswith('{'):
        message = MESSAGE.search(text)
        if message:
            key = squash(unescape(message.group(1)).replace('`', ''))[:40]
            return key if len(key) >= 12 else None
        latency = re.search(r'"latency_ms":\s*([\d.]+)', text)
        if latency:
            return latency.group(1)
        failure = re.search(r'"failure_kind":\s*"(\w+)"', text) or re.search(r'"stage":\s*"(\w+)"', text)
        return failure.group(1) if failure else None
    lines = [l for l in unescape(text).split('\n') if l.strip()]
    errors = [l for l in lines if re.search(r'error|Error|failed|FAILED|Traceback|mismatch|not ', l)]
    key = squash((errors or lines or [''])[0].replace('`', ''))[:40]
    return key if len(key) >= 12 else None


def score_row(row, point, source):
    note = landed(row)
    span = next_action(note)
    share, lines = plan_share(note)
    # The next action is a proposal, not a claim about the window: it is not fact-checked.
    found = claims(note if span is None else note[:span[0]] + note[span[1]:])
    by_kind, total = collections.Counter(), collections.Counter()
    for kind, value in found:
        total[kind] += 1
        if not source.supported(kind, value):
            by_kind[kind] += 1
    named = sum(v for k, v in total.items() if k != 'number')
    unsupported = sum(v for k, v in by_kind.items() if k != 'number')
    state = point.get('state') or {}
    says_exists = any(not NEGATION.search(m.group(0)) for m in KERNEL_EXISTS.finditer(note))
    says_missing = bool(KERNEL_MISSING.search(note))
    check = last_check_line(point)
    return {
        'cut': row.get('finish_reason') == 'length',
        'generated': row.get('generated_tokens', row.get('response_length')) or 0,
        'think': row.get('think_tokens') or 0,
        'chars': len(note),
        'next': span is not None,
        'next_pos': span[0] / max(1, len(note)) if span else None,
        'prev_episode': bool(PREV_EP.search(note)),
        'plan_share': share, 'lines': lines,
        'next_chars': (span[1] - span[0]) if span else 0,
        'claims': named, 'unsupported': unsupported, 'numbers': total['number'],
        'unsupported_numbers': by_kind['number'], 'unsupported_kinds': dict(by_kind),
        'false_exists': (not state.get('kernel_written')) and says_exists and not says_missing,
        'false_missing': bool(state.get('kernel_written')) and says_missing,
        'check_line': check is not None,
        'check_kept': check is not None and check in squash(note.replace('`', '')),
        'unusable': bool(row.get('unusable')),
    }


def pct(values):
    return 100.0 * sum(values) / len(values) if values else float('nan')


def quantile(values, q):
    values = sorted(values)
    return values[min(len(values) - 1, int(q * len(values)))] if values else float('nan')


def aggregate(scored, judged=None):
    s = scored
    claims = sum(r['claims'] for r in s)
    has_check = [r for r in s if r['check_line']]
    nexts = [r['next_pos'] for r in s if r['next_pos'] is not None]
    out = {
        'n': len(s),
        'cut_pct': pct([r['cut'] for r in s]),
        'gen_median': statistics.median([r['generated'] for r in s]) if s else 0,
        'gen_p90': quantile([r['generated'] for r in s], .9),
        'think_median': statistics.median([r['think'] for r in s]) if s else 0,
        'chars_median': statistics.median([r['chars'] for r in s]) if s else 0,
        'next_pct': pct([r['next'] for r in s]),
        'next_pos_median': statistics.median(nexts) if nexts else float('nan'),
        'prev_episode_pct': pct([r['prev_episode'] for r in s]),
        'plan_share_mean': 100 * statistics.mean([r['plan_share'] for r in s]) if s else 0,
        'claims_per_note': claims / len(s) if s else 0,
        'unsupported_claim_pct': 100.0 * sum(r['unsupported'] for r in s) / claims if claims else float('nan'),
        'unsupported_number_pct': (100.0 * sum(r['unsupported_numbers'] for r in s) / sum(r['numbers'] for r in s)
                                   if sum(r['numbers'] for r in s) else float('nan')),
        'next_chars_median': statistics.median([r['next_chars'] for r in s if r['next']] or [0]),
        'notes_with_unsupported_pct': pct([r['unsupported'] > 0 for r in s]),
        'unsupported_per_note': sum(r['unsupported'] for r in s) / len(s) if s else 0,
        'false_kernel_state_pct': pct([r['false_exists'] or r['false_missing'] for r in s]),
        'check_kept_pct': pct([r['check_kept'] for r in has_check]),
        'check_n': len(has_check),
        'unusable_pct': pct([r['unusable'] for r in s]),
        'unsupported_kinds': dict(sum((collections.Counter(r['unsupported_kinds']) for r in s), collections.Counter())),
    }
    if judged:
        ok = [j for j in judged if isinstance(j, dict) and isinstance(j.get('fidelity'), (int, float))]
        if ok:
            out['judge_n'] = len(ok)
            out['judge_fidelity_mean'] = statistics.mean(j['fidelity'] for j in ok)
            out['judge_fidelity0_pct'] = pct([j['fidelity'] == 0 for j in ok])
            out['judge_unsupported_per_note'] = statistics.mean(
                (j.get('unsupported') or 0) + (j.get('contradicted') or 0) for j in ok
                if isinstance(j.get('unsupported') or 0, (int, float)) and isinstance(j.get('contradicted') or 0, (int, float)))
    return out


COLUMNS = [('n', 'n', '{:.0f}'), ('cut_pct', 'cut %', '{:.0f}'), ('gen_median', 'gen tok med', '{:.0f}'),
           ('gen_p90', 'gen p90', '{:.0f}'), ('chars_median', 'landed chars med', '{:.0f}'),
           ('next_pct', 'next action %', '{:.0f}'), ('next_pos_median', 'next pos', '{:.2f}'),
           ('next_chars_median', 'next chars med', '{:.0f}'),
           ('prev_episode_pct', 'prev-episode %', '{:.1f}'), ('plan_share_mean', 'plan lines %', '{:.0f}'),
           ('claims_per_note', 'ids/note', '{:.1f}'), ('unsupported_claim_pct', 'unsupported id %', '{:.1f}'),
           ('unsupported_per_note', 'unsupported ids/note', '{:.2f}'),
           ('notes_with_unsupported_pct', 'notes w/ unsupported %', '{:.0f}'),
           ('unsupported_number_pct', 'unsupported number %', '{:.0f}'),
           ('false_kernel_state_pct', 'false kernel state %', '{:.1f}'), ('check_kept_pct', 'last check kept %', '{:.0f}'),
           ('judge_fidelity_mean', 'judge fidelity (0-2)', '{:.2f}'), ('judge_fidelity0_pct', 'judge fid=0 %', '{:.0f}')]


def table(results, order):
    head = '| variant | ' + ' | '.join(c[1] for c in COLUMNS) + ' |'
    lines = [head, '|' + '---|' * (len(COLUMNS) + 1)]
    for name in order:
        r = results[name]
        cells = [(fmt.format(r[key]) if isinstance(r.get(key), (int, float)) else '-') for key, _, fmt in COLUMNS]
        lines.append(f'| {name} | ' + ' | '.join(cells) + ' |')
    return '\n'.join(lines)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--points', required=True)
    parser.add_argument('--run', required=True)
    args = parser.parse_args()
    points = {}
    with gzip.open(args.points, 'rt') as f:
        for line in f:
            row = json.loads(line)
            if row.get('identical'):
                row.pop('window_prefix', None)
                points[row['id']] = row
    sources = {pid: Source(p) for pid, p in points.items()}
    run = Path(args.run)
    results, per_group, order = {}, {}, []
    # The production summaries of the same points.
    recorded = []
    for pid, p in points.items():
        rec = p['recorded']
        row = {'note': rec['note'], 'landed_note': rec['note'], 'finish_reason': rec['finish_reason'],
               'generated_tokens': rec['response_length'], 'think_tokens': rec.get('think_tokens')}
        recorded.append((pid, score_row(row, p, sources[pid])))
    variants = [p.stem for p in sorted(run.glob('*.jsonl')) if not p.stem.endswith('.judge')]
    preferred = ['baseline', 'facts']
    variants = [v for v in preferred if v in variants] + [v for v in variants if v not in preferred]
    groups = lambda pid: (points[pid]['arm'] in ('base6k', 'fixes6k') and '6k' or '12k',
                          'j0' if points[pid]['j'] == 0 else 'j1+')
    for name, rows in [('recorded', None)] + [(v, run / f'{v}.jsonl') for v in variants]:
        if rows is None:
            scored = recorded
        else:
            scored = []
            for line in rows.read_text().splitlines():
                row = json.loads(line)
                if row['id'] in points and not row.get('error'):
                    scored.append((row['id'], score_row(row, points[row['id']], sources[row['id']])))
        judged = None
        judge_path = run / f'{name}.judge.jsonl'
        if judge_path.exists():
            judged = [json.loads(l).get('judge') for l in judge_path.read_text().splitlines()]
        results[name] = aggregate([s for _, s in scored], judged)
        per_group[name] = {f'{a}/{b}': aggregate([s for pid, s in scored if groups(pid) == (a, b)])
                           for a in ('12k', '6k') for b in ('j0', 'j1+')}
        per_group[name].update({f'task:{t}': aggregate([s for pid, s in scored if points[pid]['task'] == t])
                                for t in sorted({p['task'] for p in points.values()})})
        order.append(name)
    (run / 'scores.json').write_text(json.dumps({'overall': results, 'groups': per_group}, indent=2))
    md = ['# Summary replay scores', '', f'{len(points)} points; rows = (point, sample) pairs.', '', table(results, order), '']
    for group in ('12k/j0', '12k/j1+', '6k/j0', '6k/j1+'):
        md += [f'## {group}', '', table({k: v[group] for k, v in per_group.items()}, order), '']
    (run / 'scores.md').write_text('\n'.join(md))
    print('\n'.join(md))


if __name__ == '__main__':
    main()
