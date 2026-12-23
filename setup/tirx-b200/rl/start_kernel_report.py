"""Per-episode and per-group report of start-kernel ("make this kernel faster") rollouts. CPU only.

For each episode of a start-kernel variant (examples/tirx_agent/start_kernel.py) under the given run
directories (<run>/train/group-*-episode-*/episode.json):
- status: graded or ungraded (excluded: no verdict), and the share of ungraded candidates;
- final latency: the graded winner's scored latency (tirx_performance_score), or none;
- speedup over the start: start latency (what the reward compared with, tirx_start_reference, else the variant's
  recorded latency_ms) / final latency, binned with
  the reward's 2% band (start_min_speedup): faster (> 1.02), same, slower (< 1/1.02), start
  (no kernel verified, graded as the start kernel because it counts as correct from the beginning:
  start_kernel_unevaluated), fail (graded -1, no correct kernel);
  start_measured_ms is the episode's own measure of the unchanged start bytes, when it evaluated them
  (a result answered from the start kernel's stored grade, start_grade.py, is not one: pregraded_candidates
  counts those);
- kept or rewrote the start: the final kernel's line similarity to the start (difflib ratio; identical when
  the bytes are equal), on the winner, else the last evaluated candidate;
- key features (detected in the source, comments and docstrings left out): tcgen05 MMA, TMA, 2-CTA
  (cta_group 2) and mma.sync, in the start and the final kernel, and which changed;
and for each group (one run's group index, normally 20 siblings) the bin counts and whether its graded
episodes' bins vary at all (no variance: no group-relative signal).

usage: start_kernel_report.py <run dir>... [--json out.json]
"""
import argparse
import difflib
import hashlib
import io
import json
from pathlib import Path
import re
import sys
import tokenize

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from examples.tirx_agent import start_kernel  # noqa: E402
from examples.tirx_agent.performance_reward import REWARD_DEFAULTS, failure_credit  # noqa: E402
from examples.tirx_agent.start_grade import MARKER, PHASE  # noqa: E402

BAND = 1 + REWARD_DEFAULTS['start_min_speedup']
# Source patterns of the key features. Kernels spell instructions as txl/T calls
# (txl.ptx.tcgen05.alloc.cta_group__2...) or as PTX strings ("tcgen05.mma.cta_group::2.kind::f16").
FEATURES = {
    'tcgen05': re.compile(r'tcgen05[._]mma|tcgen05\.encode_instr_descriptor'),
    'tma': re.compile(r'cp\.async_?\.bulk\.tensor|cu_tensor_map_encode'),
    'cta2': re.compile(r'cta_group(::|__)2|cta_group\s*=\s*2'),
    'mma_sync': re.compile(r'\bmma\.sync'),
}


def code_text(source):
    """The source without comments and docstrings (string statements); the source itself if it does
    not tokenize."""
    try:
        tokens = list(tokenize.generate_tokens(io.StringIO(source).readline))
    except (tokenize.TokenError, IndentationError, SyntaxError):
        return source
    lines = source.splitlines(keepends=True)
    offsets = [0]
    for line in lines:
        offsets.append(offsets[-1] + len(line))
    text, previous = list(source), tokenize.NEWLINE
    for token in tokens:
        if token.type == tokenize.NL:
            continue
        dropped = token.type == tokenize.COMMENT or (
            token.type == tokenize.STRING and previous in (tokenize.NEWLINE, tokenize.INDENT, tokenize.DEDENT))
        if dropped:
            start = offsets[token.start[0] - 1] + token.start[1]
            end = offsets[token.end[0] - 1] + token.end[1]
            text[start:end] = ' ' * (end - start)
        if token.type != tokenize.COMMENT:
            previous = token.type
    return ''.join(text)


def features(source):
    if source is None:
        return None
    text = code_text(source)
    return sorted(name for name, pattern in FEATURES.items() if pattern.search(text))


def similarity(start, final):
    if final is None:
        return None
    return round(difflib.SequenceMatcher(None, start.splitlines(), final.splitlines(), autojunk=False).ratio(), 3)


def speed_bin(speedup):
    if speedup is None:
        return 'fail'
    return 'faster' if speedup > BAND else 'slower' if speedup < 1 / BAND else 'same'


def ungraded_candidate(candidate):
    report = candidate.get('deferred_report', candidate.get('report') or {})
    return not report.get('correct') and failure_credit(report) is None


def episode_row(path):
    sample = json.loads(path.read_text())
    meta = sample['metadata']
    record = meta.get('tirx_start_kernel')
    variant_id = (record or {}).get('variant') or meta.get(start_kernel.FIELD)
    if variant_id is None:
        return None
    variant = start_kernel.get_variant(variant_id)
    start_source = variant.source
    start_ms = (meta.get('tirx_start_reference') or record or {}).get('latency_ms', variant.latency_ms)
    score = meta.get('tirx_performance_score') or {}
    candidates = meta.get('tirx_candidates', [])
    graded = score.get('reward') is not None
    best = meta.get('tirx_best') or {}
    final_ms = score.get('median_latency_ms') if graded and score.get('failure_kind') is None else None
    if final_ms is not None and best.get('source') is not None:
        final_source, source_kind = best['source'], 'winner'
    elif candidates:
        final_source, source_kind = candidates[-1].get('source'), 'last_candidate'
    else:
        final_source, source_kind = None, None
    speedup = start_ms / final_ms if final_ms else None
    measured = [c['report']['latency_ms'] for c in candidates
                if c.get('sha256') == variant.sha256 and c['report'].get('correct') and c['report'].get('latency_ms')
                and MARKER not in c['report']]
    start_features, final_features = features(start_source), features(final_source)
    final_sha = hashlib.sha256(final_source.encode()).hexdigest() if final_source is not None else None
    return {
        'run': path.parents[2].name, 'group': sample.get('group_index'), 'episode': path.parent.name,
        'variant': variant_id, 'task': variant.task, 'rung': variant.rung,
        'start_sha256': variant.sha256, 'start_ms': start_ms,
        'start_measured_ms': min(measured) if measured else None,
        'status': 'graded' if graded else 'ungraded', 'termination': meta.get('tirx_termination'),
        'final_ms': final_ms, 'speedup': round(speedup, 4) if speedup else None,
        'bin': 'ungraded' if not graded else 'start' if score.get('start_kernel_unevaluated') else speed_bin(speedup),
        'final_source': source_kind, 'identical_to_start': final_sha == variant.sha256 if final_sha else None,
        'similarity': similarity(start_source, final_source),
        'start_features': start_features, 'final_features': final_features,
        'features_added': sorted(set(final_features) - set(start_features)) if final_features is not None else None,
        'features_removed': sorted(set(start_features) - set(final_features)) if final_features is not None else None,
        'candidates': len(candidates), 'ungraded_candidates': sum(ungraded_candidate(c) for c in candidates),
        'pregraded_candidates': sum(MARKER in (c.get('report') or {}) for c in candidates),
        # The final timing is the start kernel's stored grade, shared by its episodes, not a measurement.
        'final_pregraded': ((score.get('rechecks_reused_from') or {}).get('phase') == PHASE
                            or MARKER in (meta.get('tirx_report') or {})),
        'start_evaluated': any(c.get('sha256') == variant.sha256 for c in candidates),
    }


def group_rows(rows):
    groups = {}
    for row in rows:
        groups.setdefault((row['run'], row['group']), []).append(row)
    out = []
    for (run, group), members in sorted(groups.items(), key=lambda item: (item[0][0], str(item[0][1]))):
        bins = [m['bin'] for m in members]
        graded = [b for b in bins if b != 'ungraded']
        counts = {b: bins.count(b) for b in ('faster', 'same', 'slower', 'start', 'fail', 'ungraded')}
        graded = ['same' if b == 'start' else b for b in graded]  # the same reward
        out.append({'run': run, 'group': group, 'variant': members[0]['variant'], 'episodes': len(members),
                    **counts, 'final_pregraded': sum(m['final_pregraded'] for m in members),
                    'bins_vary': len(set(graded)) > 1,
                    'speedups_vary_among_correct': len({b for b in graded if b != 'fail'}) > 1})
    return out


def fmt(value):
    if value is None:
        return '-'
    if isinstance(value, float):
        return f'{value:.4g}'
    if isinstance(value, list):
        return ','.join(value) or '()'
    return str(value)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('runs', nargs='+', type=Path)
    parser.add_argument('--json', type=Path)
    args = parser.parse_args()
    rows = []
    for run in args.runs:
        for path in sorted(run.glob('train/group-*-episode-*/episode.json')):
            row = episode_row(path)
            if row is not None:
                rows.append(row)
    columns = ['run', 'group', 'episode', 'variant', 'status', 'termination', 'start_ms', 'start_measured_ms',
               'final_ms', 'speedup', 'bin', 'final_source', 'identical_to_start', 'similarity',
               'start_features', 'final_features', 'features_added', 'features_removed', 'candidates',
               'ungraded_candidates', 'pregraded_candidates', 'final_pregraded']
    print('\t'.join(columns))
    for row in rows:
        print('\t'.join(fmt(row[c]) for c in columns))
    groups = group_rows(rows)
    print()
    gcols = ['run', 'group', 'variant', 'episodes', 'faster', 'same', 'slower', 'start', 'fail', 'ungraded',
             'final_pregraded', 'bins_vary',
             'speedups_vary_among_correct']
    print('\t'.join(gcols))
    for group in groups:
        print('\t'.join(fmt(group[c]) for c in gcols))
    episodes, candidates = len(rows), sum(r['candidates'] for r in rows)
    ungraded = sum(r['status'] == 'ungraded' for r in rows)
    ungraded_candidates = sum(r['ungraded_candidates'] for r in rows)
    pregraded = sum(r['pregraded_candidates'] for r in rows)
    print(f'\nepisodes {episodes}, ungraded {ungraded} ({100 * ungraded / max(episodes, 1):.1f}%); candidates '
          f'{candidates}, ungraded {ungraded_candidates} ({100 * ungraded_candidates / max(candidates, 1):.1f}%)'
          + (f'; {pregraded} candidates answered from the start kernel\'s stored grade, not evaluated' if pregraded else ''))
    if args.json:
        args.json.write_text(json.dumps({'episodes': rows, 'groups': groups}, indent=1) + '\n')


if __name__ == '__main__':
    main()
