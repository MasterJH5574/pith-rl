"""Replay compaction points under summary variants against a running SGLang server.

For each point (extract.py) and variant (variants.json, or a JSON object on the command line) it
rebuilds the summary request with the controller's ask rendering on top of the point's exact
summary_base + window tokens, applies the controller's caps (Checkpoint.after_exchange.caps, without
the episode budget), samples like production (the point's recorded sampling params: T=1, top_p=1,
top_k=-1, max_new_tokens = the cap) and post-processes like the controller: thinking first (closed by
the controller at think_tokens), then the note; a note cut at its cap is cleaned with clean_cut and
the arm's truncation marker. A delta variant lands the previous note followed by the update.

Outputs <out>/<variant>.jsonl, one row per (point, sample); rows already present are skipped.
With --judge it also asks the same server (greedy, thinking off) to check each sample-0 note
against its window and writes <out>/<variant>.judge.jsonl (model-judged, not ground truth).

usage (inside the container that serves the model):
  python replay.py --points points.jsonl.gz --out runs/<name> --variants baseline facts ... \
      [--samples 2] [--url http://127.0.0.1:30000] [--judge] [--limit N]
  a new variant without editing variants.json: --variant-json '{"name": "x", "append": "..."}'
"""
import argparse
import concurrent.futures
import gzip
import json
from pathlib import Path
import sys
import threading
import time
import urllib.request

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import CONTEXT_TOKENS, C, ask_ids, load_variants, variant_request, variant_settings  # noqa: E402

MODEL = '/mnt/weka/shrd/ci/haok/pith-rl/tirx-rl-integration/workspace/models/Qwen3.8-27B'
JUDGE_TOKENS = 600
JUDGE = """Do not write a checkpoint now. Below is a checkpoint that was written from the conversation above, to replace it. Check it against the conversation above (the task prompt and everything after it), as a strict reviewer.

For every concrete claim in the checkpoint (a file path, a function or API name, a number, an error message, a command and its result, a statement that a file was written, a check passed or failed, or an evaluation returned something), decide whether the conversation above supports it.

Reply with one JSON object and nothing else:
{{"claims": <number of concrete claims you checked>,
 "unsupported": <claims the conversation does not support>,
 "contradicted": <claims the conversation contradicts>,
 "examples": [<up to 3 short quotes of unsupported or contradicted claims>],
 "last_result_kept": "yes" | "no" | "no result in conversation",
 "next_action_concrete": "yes" | "no",
 "fidelity": 0 | 1 | 2}}
fidelity: 2 = every claim supported and the latest state is right; 1 = minor errors or omissions; 0 = a material false claim or a wrong latest state.

Checkpoint:
<<<
{note}
>>>"""


class Server:
    def __init__(self, url, tokenizer):
        self.url = url.rstrip('/')
        self.tokenizer = tokenizer

    def generate(self, ids, params):
        body = json.dumps({'input_ids': ids, 'sampling_params': params, 'return_logprob': True}).encode()
        for attempt in range(5):
            try:
                request = urllib.request.Request(self.url + '/generate', data=body,
                                                 headers={'Content-Type': 'application/json'})
                with urllib.request.urlopen(request, timeout=3600) as response:
                    output = json.loads(response.read())
                pairs = output['meta_info']['output_token_logprobs']
                return [p[1] for p in pairs], output['meta_info']['finish_reason']['type']
            except Exception:
                if attempt == 4:
                    raise
                time.sleep(10 * (attempt + 1))


def closed_at(tokenizer, ids):
    """Leading tokens up to and including </think>, or None (Checkpoint.after_exchange.closed_at)."""
    if '</think>' not in tokenizer.decode(ids, skip_special_tokens=False):
        return None
    lo, hi = 1, len(ids)
    while lo < hi:
        mid = (lo + hi) // 2
        if '</think>' in tokenizer.decode(ids[:mid], skip_special_tokens=False):
            hi = mid
        else:
            lo = mid + 1
    return lo


def summarize(server, point, variant):
    """One summary sample, as Checkpoint.after_exchange.summarize builds it (no retry, no rewrite)."""
    tok = server.tokenizer
    summary_tokens, thinking, think_tokens, marker = variant_settings(variant)
    prefix = point['window_prefix'] + ask_ids(tok, variant_request(variant, point), thinking)
    room = CONTEXT_TOKENS - len(prefix)
    if thinking:
        room -= C.THINK_RESERVE
        think_cap = min(think_tokens, max(0, room - C.MIN_SUMMARY_TOKENS))
        cap = min(summary_tokens, room - think_cap)
    else:
        think_cap, cap = 0, min(summary_tokens, room)
    params = {k: v for k, v in point['sampling'].items() if k != 'max_new_tokens'}
    started = time.monotonic()
    thought = closed = None
    if cap < 1:
        return {'prompt_tokens': len(prefix), 'cap': cap, 'error': 'no room'}
    if not thinking:
        ids, reason = server.generate(prefix, {**params, 'max_new_tokens': cap})
        note = tok.decode(ids, skip_special_tokens=True).split('</think>')[-1].strip()
        generated = len(ids)
    else:
        ids, reason = server.generate(prefix, {**params, 'max_new_tokens': think_cap})
        generated = len(ids)
        thought, closed = closed_at(tok, ids), False
        if thought is None and reason == 'length':
            ids = ids + tok.encode(C.THINK_CLOSE, add_special_tokens=False)
            thought, closed = len(ids), True
        if thought is not None and reason == 'length' and cap - (len(ids) - thought) > 0:
            more, reason = server.generate(prefix + ids, {**params, 'max_new_tokens': cap - (len(ids) - thought)})
            ids, generated = ids + more, generated + len(more)
        if thought is not None and len(ids) - thought > cap:
            reason = 'length'
        note = tok.decode(ids[thought:], skip_special_tokens=True).strip() if thought is not None else ''
    raw = note
    if reason == 'length' and note:
        note = C.clean_cut(note, marker)
    landed = note
    if variant.get('delta') and point.get('previous_note'):
        landed = point['previous_note'].rstrip() + '\n\nUpdate since that checkpoint:\n' + note
    note_ids = ids[thought:] if thought is not None else ids
    return {'prompt_tokens': len(prefix), 'cap': cap, 'think_cap': think_cap, 'finish_reason': reason,
            'generated_tokens': generated, 'note_tokens': len(note_ids), 'think_tokens': thought or 0,
            'think_closed_by_controller': closed, 'raw_note': raw, 'note': note, 'landed_note': landed,
            'unusable': C.unusable(note, reason), 'seconds': round(time.monotonic() - started, 1)}


def judge(server, point, note):
    tok = server.tokenizer
    prefix = point['window_prefix'] + ask_ids(tok, JUDGE.format(note=note), False)
    room = CONTEXT_TOKENS + 16384 - len(prefix)
    ids, reason = server.generate(prefix, {'temperature': 0, 'max_new_tokens': min(JUDGE_TOKENS, room),
                                           'skip_special_tokens': True})
    text = tok.decode(ids, skip_special_tokens=True).split('</think>')[-1].strip()
    parsed = None
    start, end = text.find('{'), text.rfind('}')
    if start >= 0 and end > start:
        try:
            parsed = json.loads(text[start:end + 1])
        except json.JSONDecodeError:
            parsed = None
    return {'judge_text': text, 'judge': parsed, 'judge_finish': reason}


def load_points(path, limit=None):
    rows = []
    with gzip.open(path, 'rt') as f:
        for line in f:
            row = json.loads(line)
            if row.get('identical') and row.get('window_prefix'):
                rows.append(row)
    return rows[:limit] if limit else rows


def done_keys(path):
    keys = set()
    if path.exists():
        for line in path.read_text().splitlines():
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            keys.add((row['id'], row.get('sample', 0)))
    return keys


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--points', required=True)
    parser.add_argument('--out', required=True)
    parser.add_argument('--variants', nargs='*', default=[])
    parser.add_argument('--variant-json', action='append', default=[])
    parser.add_argument('--variants-file')
    parser.add_argument('--samples', type=int, default=2)
    parser.add_argument('--url', default='http://127.0.0.1:30000')
    parser.add_argument('--workers', type=int, default=96)
    parser.add_argument('--limit', type=int)
    parser.add_argument('--judge', action='store_true')
    parser.add_argument('--judge-only', action='store_true')
    args = parser.parse_args()
    from transformers import AutoTokenizer
    server = Server(args.url, AutoTokenizer.from_pretrained(MODEL))
    library = load_variants(args.variants_file)
    variants = {name: library[name] for name in args.variants}
    for text in args.variant_json:
        spec = json.loads(text)
        variants[spec.pop('name')] = spec
    points = load_points(args.points, args.limit)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    recorded = json.loads((out / 'variants.json').read_text()) if (out / 'variants.json').exists() else {}
    (out / 'variants.json').write_text(json.dumps({**recorded, **variants}, indent=2))
    lock = threading.Lock()
    print(f'{len(points)} points, variants {list(variants)}, {args.samples} samples', flush=True)

    jobs = []
    if not args.judge_only:
        for name, variant in variants.items():
            have = done_keys(out / f'{name}.jsonl')
            for point in points:
                for sample in range(args.samples):
                    if (point['id'], sample) not in have:
                        jobs.append(('summary', name, variant, point, sample))
    # Point-major order keeps a point's window in the radix cache while its variants run.
    order = {p['id']: i for i, p in enumerate(points)}
    jobs.sort(key=lambda j: (order[j[3]['id']], j[1], j[4]))

    def run(job):
        kind, name, variant, point, sample = job
        if kind == 'summary':
            row = {'id': point['id'], 'variant': name, 'sample': sample, **summarize(server, point, variant)}
            path = out / f'{name}.jsonl'
        else:
            row = {'id': point['id'], 'variant': name, 'sample': 0, **judge(server, point, sample)}
            path = out / f'{name}.judge.jsonl'
        with lock, open(path, 'a') as f:
            f.write(json.dumps(row) + '\n')
        return kind

    def execute(batch, label):
        started, count = time.monotonic(), 0
        with concurrent.futures.ThreadPoolExecutor(args.workers) as pool:
            for future in concurrent.futures.as_completed([pool.submit(run, j) for j in batch]):
                future.result()
                count += 1
                if count % 200 == 0 or count == len(batch):
                    print(f'{label}: {count}/{len(batch)} in {time.monotonic() - started:.0f}s', flush=True)

    if jobs:
        execute(jobs, 'summaries')
    if args.judge or args.judge_only:
        judge_jobs = []
        by_id = {p['id']: p for p in points}
        for name in variants:
            have = done_keys(out / f'{name}.judge.jsonl')
            path = out / f'{name}.jsonl'
            rows = [json.loads(l) for l in path.read_text().splitlines()] if path.exists() else []
            for row in rows:
                if row.get('sample') == 0 and row['id'] in by_id and (row['id'], 0) not in have and row.get('landed_note'):
                    judge_jobs.append(('judge', name, None, by_id[row['id']], row['landed_note']))
        judge_jobs.sort(key=lambda j: (order[j[3]['id']], j[1]))
        if judge_jobs:
            execute(judge_jobs, 'judge')


if __name__ == '__main__':
    main()
