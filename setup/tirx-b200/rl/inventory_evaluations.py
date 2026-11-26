"""Operator-only: every evaluate call of given run directories, with its source and outcome.

Reads <run>/train/<episode>/evaluations/preflight-NNN{,-retryK}.{py,json,timing.json} (written by
checked_evaluator) and each episode's manifest/episode.json for the task. Nothing is changed.
  inventory_evaluations.py <output_dir> <run_dir>...
Writes <output_dir>/evaluations.jsonl (one row per evaluate call) and <output_dir>/kernels/<sha256>.py
(one file per distinct source).
"""
import argparse
import hashlib
import json
from pathlib import Path
import re



def outcome(report):
    """The recorded gate outcome: a gate failure kind, or 'clean' with the GPU result."""
    if report.get('evaluated_by') == 'gpu':
        if report.get('correct'):
            return 'clean', 'gpu_correct'
        return 'clean', 'gpu_' + str(report.get('failure_kind') or 'failed')
    return str(report.get('failure_kind') or 'unknown'), None


def gate_seconds(stem):
    timing = stem.with_name(stem.name + '.timing.json')
    if not timing.exists():
        return None, None
    data = json.loads(timing.read_text())
    durations = data.get('durations', {})
    return durations.get('checks'), durations.get('total')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('output')
    parser.add_argument('runs', nargs='+')
    args = parser.parse_args()
    out = Path(args.output)
    (out / 'kernels').mkdir(parents=True, exist_ok=True)
    rows = []
    for run in map(Path, args.runs):
        for episode in sorted((run / 'train').glob('group-*-episode-*')):
            evaluations = episode / 'evaluations'
            if not evaluations.is_dir():
                continue
            task, candidates = None, {}
            try:
                data = json.loads((episode / 'episode.json').read_text())
                task = data['metadata'].get('task')
                for index, cand in enumerate(data['metadata'].get('tirx_candidates') or []):
                    candidates.setdefault(cand.get('sha256'), []).append(index)
            except (OSError, ValueError, KeyError):
                pass
            for source_file in sorted(evaluations.glob('preflight-*.py')):
                stem = source_file.with_suffix('')
                if not re.fullmatch(r'preflight-\d+', stem.name):
                    continue  # retries are folded into their first attempt below
                source = source_file.read_text()
                sha = hashlib.sha256(source.encode()).hexdigest()
                (out / 'kernels' / f'{sha}.py').write_text(source)
                report_file = stem.with_suffix('.json')
                report = json.loads(report_file.read_text()) if report_file.exists() else {}
                gate, gpu = outcome(report) if report else ('missing', None)
                checks_s, total_s = gate_seconds(stem)
                retries = sorted(evaluations.glob(stem.name + '-retry*.timing.json'))
                for retry in retries:
                    extra = json.loads(retry.read_text()).get('durations', {})
                    checks_s = (checks_s or 0) + (extra.get('checks') or 0)
                    total_s = (total_s or 0) + (extra.get('total') or 0)
                diag = None
                for item in (report.get('cpu_checks') or {}).values():
                    if isinstance(item, dict) and item.get('compile_diagnostic'):
                        diag = item['compile_diagnostic']
                checks = report.get('cpu_checks') or {}
                rows.append({
                    'run': run.name, 'episode': episode.name, 'preflight': stem.name, 'task': task, 'sha256': sha,
                    'candidate_indices': candidates.get(sha, []), 'gate': gate, 'gpu': gpu,
                    'stage': report.get('stage'), 'evaluated_by': report.get('evaluated_by'),
                    'reused_cpu_checks': report.get('cpu_checks_reused_from'),
                    'gate_checks_s': checks_s, 'gate_total_s': total_s, 'retries': len(retries),
                    'checker_kinds': {k: v.get('failure_kind') for k, v in checks.items() if isinstance(v, dict)},
                    'compile_diagnostic': diag, 'latency_ms': report.get('latency_ms'),
                    'gpu_stage': report.get('stage') if gate == 'clean' else None,
                    'error': (report.get('error') or '')[-400:] or None,
                })
    with (out / 'evaluations.jsonl').open('w') as f:
        for row in rows:
            f.write(json.dumps(row) + '\n')
    print(len(rows), 'evaluate calls,', len({r['sha256'] for r in rows}), 'distinct sources')


if __name__ == '__main__':
    main()
