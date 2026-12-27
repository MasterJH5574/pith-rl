"""cases.py [--start]: one kernel with a known right answer (cases/<name>/, or a starting kernel) through the CPU gate, as evaluate runs it.
cases/<name>/expect.json: task, and
  right     passes: both checks end without an objection | refused | not passed: not both checks may say passed, and none that ended without a clean verdict
  verdicts  what the checks may say of a kernel that passes (default: clean)
  checks    {check: {"kind": failure kind, "findings": [kinds that must be among them]}} of a refused kernel
  says      regular expressions, each found in what the checks say
  fewer_blocks  the checks ran fewer blocks than the launch has
  origin    when the wrong result was seen, and what was wrong
A new case is a new folder with these two files: nothing else lists them."""
import asyncio, hashlib, json, os, re, sys
from runtime import HERE, OUT, finish, gate


def reason(check):
    """Why the check has no clean verdict, in its own words: the error, else what the checker's report says of its end. A waiver names one defect by this text."""
    r = check.get('report') or {}; native = r.get('native') or {}
    end = native.get('execution_error') or native.get('incomplete')
    return ' '.join(s for s in (str(check.get('error') or ''), str(r.get('summary') or ''), json.dumps(end) if end else '') if s)[:500]


def judge(expect, row):
    """Why the row is not the right answer; an empty list when it is."""
    checks, why = row['checks'], []
    if row['error'] or not checks: return [f"no answer from the gate: {row['error']}"]
    report = {n: c.get('report') or {} for n, c in checks.items()}
    ok = {n: c['status'] == 'passed' and report[n].get('verdict') in expect.get('verdicts', ['clean']) for n, c in checks.items()}
    said = {n: f"{n} {c['status']}, {c.get('failure_kind') or report[n].get('verdict') or 'no verdict'}: {reason(c)}" for n, c in checks.items()}
    if expect['right'] == 'passes':
        why += [f'a correct kernel does not pass: {said[n]}' for n in ok if not ok[n]] + [f'{m} did not run' for m in ('synccheck', 'racecheck') if m not in checks]
    elif expect['right'] == 'not passed':
        stopped = [said[n] for n, c in checks.items() if c['status'] == 'passed' and not ok[n]]
        if stopped: why.append('a check that stopped without a verdict counts as passed: ' + '; '.join(stopped))
        elif all(ok.values()): why.append('a wrong kernel passes')
    else:
        assert expect['right'] == 'refused', expect['right']
        if all(ok.values()): why.append('a wrong kernel passes')
        for name, want in expect.get('checks', {}).items():
            kinds = {str(f.get('kind')) for f in (report.get(name) or {}).get('findings') or []}
            if name not in checks or checks[name].get('failure_kind') != want['kind'] or not set(want.get('findings', [])) <= kinds:
                why.append(f"{name}: wanted {want}, got {said.get(name, 'no such check')} {sorted(kinds)}")
    text = json.dumps(checks)
    why += [f'nothing says /{p}/' for p in expect.get('says', []) if not re.search(p, text)]
    if expect.get('fewer_blocks'):
        n = [r.get('analysis_normalization') or {} for r in report.values()]
        if not any((x.get('checked_ctas') or 0) < (x.get('launched_ctas') or 0) for x in n): why.append('no check ran fewer blocks than the launch has')
    return why


async def main():
    name = os.environ['RELEASE_ONLY']
    if '--start' in sys.argv:
        from examples.tirx_agent.start_kernel import get_variant
        v = get_variant(name); source, expect = v.source, {'task': v.task, 'size': v.shape, 'right': 'passes'}
    else:
        folder = HERE / 'cases' / name; source, expect = (folder / 'kernel.py').read_text(), json.loads((folder / 'expect.json').read_text())
        assert hashlib.sha256(source.encode()).hexdigest() == expect['sha256'], 'not the kernel that was recorded'
    row = await gate(source, expect['task'], expect.get('size'))
    why = judge(expect, row)
    if row['exit'] is None: finish(False, why[0], broke=True)
    if why: (OUT / 'checks.json').write_text(json.dumps(row['checks'], default=str))
    finish(not why, '; '.join(why), ['needs the second, longer try of the gate'] if row['late'] and expect['right'] == 'passes' else [], seconds=row['seconds'], late=row['late'],
           checks={n: [c['status'], c.get('failure_kind'), (c.get('report') or {}).get('verdict'), reason(c)] for n, c in row['checks'].items()})


if __name__ == '__main__':
    asyncio.run(main())
