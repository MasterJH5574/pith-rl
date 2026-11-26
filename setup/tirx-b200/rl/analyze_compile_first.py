"""Operator-only: tables for the compile-first question from inventory and measurement rows.
  analyze_compile_first.py <evaluations.jsonl> <results.jsonl>...
Prints Markdown tables; nothing else is written.
"""
import collections
import json
import sys


def q(values, p):
    values = sorted(values)
    if not values:
        return None
    k = (len(values) - 1) * p
    lo, hi = int(k), min(int(k) + 1, len(values) - 1)
    return round(values[lo] + (values[hi] - values[lo]) * (k - lo), 2)


def stats(values):
    return f'{q(values, .5)} / {q(values, .9)} / {round(max(values), 1) if values else None} (n={len(values)})'


def compile_class(row):
    dump = row.get('dump') or {}
    if 'infrastructure_error' in row or not dump.get('status'):
        return 'no_result'
    if dump.get('killed_by_timeout'):
        return 'dump_timeout'
    if dump.get('failure_kind') is None:
        return 'compiles'
    return dump['failure_kind']  # source_contract, trace_error, compile_error


def main():
    calls = [json.loads(l) for l in open(sys.argv[1])]
    measured = {}
    for path in sys.argv[2:]:
        for line in open(path):
            if line.strip():
                row = json.loads(line)
                if row['sha256'] not in measured or 'infrastructure_error' in measured[row['sha256']]:
                    measured[row['sha256']] = row
    first = {}
    for c in calls:
        if c['gate'] == 'missing':
            continue
        first.setdefault(c['sha256'], c)
    print(f'{len(calls)} evaluate calls, {len({c["sha256"] for c in calls})} distinct sources, '
          f'{len(first)} with a recorded outcome, {len(measured)} measured')
    print('infrastructure errors:', [s[:10] for s, r in measured.items() if compile_class(r) == 'no_result'])

    def outcome(c):
        return c['gate'] if c['gate'] != 'clean' else 'clean→' + c['gpu'].removeprefix('gpu_')

    # 1. Cross-tab over distinct sources.
    table = collections.defaultdict(collections.Counter)
    classes = set()
    for sha, c in first.items():
        cls = compile_class(measured.get(sha, {}))
        classes.add(cls)
        table[outcome(c)][cls] += 1
    cols = [k for k in ('compiles', 'compile_error', 'trace_error', 'source_contract', 'dump_timeout', 'no_result')
            if k in classes]
    print('\n### Distinct sources: recorded gate outcome × dump result\n')
    print('| recorded outcome | ' + ' | '.join(cols) + ' | total |')
    print('|---|' + '---|' * (len(cols) + 1))
    for out in sorted(table, key=lambda k: -sum(table[k].values())):
        print(f'| {out} | ' + ' | '.join(str(table[out][k] or '') for k in cols) + f' | {sum(table[out].values())} |')

    # 2. Stage agreement for the CPU-rejected ones and mismatches.
    print('\n### Sources whose dump stage differs from the recorded stage\n')
    for sha, c in first.items():
        cls = compile_class(measured.get(sha, {}))
        out = outcome(c)
        same = (out == cls) or (out.startswith('clean→') and cls == 'compiles') or \
               (out in ('checker_findings', 'checker_unsupported', 'cpu_check_budget_exceeded', 'checker_execution')
                and cls == 'compiles')
        if not same:
            d = measured.get(sha, {}).get('dump', {})
            err = (d.get('error_head') or '').strip().splitlines()
            print(f'- {c["run"]} {c["episode"]} {c["preflight"]} {c["task"]} {sha[:10]}: recorded {out}, dump {cls}: '
                  f'{(err[0] if err else "")[:220]}')

    # 3. Time. Per first-time gate call (not a cache reuse), using the paired measurement.
    added_inproc, added_proc, dump_inproc, dump_proc, gate_meas, gate_rec, net = [], [], [], [], [], [], []
    by_outcome = collections.defaultdict(list)
    for c in calls:
        if c['gate'] == 'missing' or c['reused_cpu_checks'] or (c['gate_checks_s'] is None and c['gate'] != 'cpu_check_budget_exceeded'):
            continue
        if c['gate'] == 'cpu_check_budget_exceeded' and c['gate_checks_s'] is None:
            continue  # an overrun answered from the overrun cache: no gate ran
        m = measured.get(c['sha256'], {})
        d = m.get('dump') or {}
        if 'dump_s' not in d:
            continue
        compiles = d.get('failure_kind') is None
        # The dump's own increment: in-process (inside cpu_gate.py, imports shared) or a separate process.
        inproc = d['dump_s'] if compiles or d.get('failure_kind') == 'compile_error' else 0.0
        proc = d['wall_s'] if compiles or d.get('failure_kind') == 'compile_error' else 0.0
        checks = m.get('gate_checks_s') if m.get('gate_checks_s') is not None else c['gate_checks_s']
        # A kernel that fails the dump would stop there: its checks (and any later diagnostic) are saved.
        saved = 0.0 if compiles else (checks or 0) - (d.get('import_s', 0) + d['dump_s'])
        if d.get('failure_kind') in ('source_contract', 'trace_error'):
            saved = 0.0  # the same first stage fails either way, in the same time
        added_inproc.append(inproc)
        added_proc.append(proc)
        net.append(inproc - max(saved, 0))
        dump_inproc.append(d['dump_s'])
        dump_proc.append(d['wall_s'])
        if m.get('gate_checks_s') is not None:
            gate_meas.append(m['gate_checks_s'])
        gate_rec.append(c['gate_checks_s'])
        by_outcome[outcome(c)].append((d['dump_s'], d['wall_s'], m.get('gate_checks_s'), c['gate_checks_s']))
    print('\n### Time per gate call (median / p90 / max, seconds)\n')
    print(f'- dump in-process (after imports): {stats(dump_inproc)}')
    print(f'- dump as its own process (wait4 wall): {stats(dump_proc)}')
    print(f'- gate checks, re-measured in the same sandbox: {stats(gate_meas)}')
    print(f'- gate checks, recorded in production: {stats([x for x in gate_rec if x is not None])}')
    print(f'- added per call, dump first inside cpu_gate.py: {stats(added_inproc)}')
    print(f'- added per call, dump as a separate process: {stats(added_proc)}')
    print(f'- net per call after skipping checks of non-compiling kernels (in-process): {stats(net)}')
    print('\n| recorded outcome | calls | dump in-process | dump process | gate re-measured | gate recorded |')
    print('|---|---|---|---|---|---|')
    for out, rows in sorted(by_outcome.items(), key=lambda kv: -len(kv[1])):
        col = lambda i: q([r[i] for r in rows if r[i] is not None], .5)
        print(f'| {out} | {len(rows)} | {col(0)} | {col(1)} | {col(2)} | {col(3)} |')


if __name__ == '__main__':
    main()
