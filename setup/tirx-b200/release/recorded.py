"""recorded.py first|rest: kernels that models wrote, through the gate, against what recorded.json says of each: status, failure kind, verdict and kinds of
findings of both checks. "first" are the 40 that show the most kinds of outcomes in the least time. The sources are kept on the cluster (site: recorded_kernels),
found by their digest. A stopped run goes on: each kernel's row is kept beside the results of its key. A row that differs is run once more; both rows are told.
Of a kernel that needs the longer second try only its result counts, as in evaluate. A row with "limit" gets one attempt of that many seconds: its checks take longer than
evaluate allows, so evaluate gives no verdict, and only a longer run can show whether a change altered it.
A check that says passed and ended without a verdict is never the recorded result, whatever was recorded. The rows with "no_verdict" name kernels where this is a known
defect: the case named there fails for it. Here they are measured twice and told by name with every outcome, and count as neither the same nor different."""
import asyncio, hashlib, json, os, sys
from pathlib import Path
from runtime import HERE, brief, finish, gate, runtime, side_by_side

KEEP = Path(os.environ['RELEASE_KEEP'])


def no_verdict(t): return any(c[0] == 'passed' and c[2] in (None, 'error', 'incomplete') for c in t['checks'].values())


def agrees(row, checks):
    """The recorded result, or for a row with "varies" the same status, failure kind and verdict with at least the recorded kinds. Where the row's "one_of" names
    the kinds a check may stop at, that check reports one or more of these and nothing else."""
    if checks == row['expected']: return True
    if not row.get('varies') or {k: v[:3] for k, v in checks.items()} != {k: v[:3] for k, v in row['expected'].items()}: return False
    allowed = row.get('one_of', {})
    return all(bool(checks[k][3]) and set(checks[k][3]) <= set(allowed[k]) if k in allowed else set(v[3]) <= set(checks[k][3]) for k, v in row['expected'].items())


async def main():
    first = {'first': True, 'rest': False}[sys.argv[1]]
    sources = Path(json.loads(Path(os.environ['RELEASE_SITE']).read_text())['recorded_kernels'])
    rows = [r for r in json.loads((HERE / 'recorded.json').read_text())['kernels'] if r['first'] == first]
    if not first:  # one of the parts of items.json, each with its share of the long ones, the longest first, so that no lane waits for one at the end
        part, parts = map(int, os.environ['RELEASE_ONLY'].split('-of-'))
        rows = sorted(rows, key=lambda r: (-r['wall'], r['name']))[part - 1::parts]
    run, bad, varied, late, retried, broke, known, wrong = runtime(), [], [], [], [], [], [], {}

    async def one(r):
        kept = KEEP / f"{r['name']}.json"; tries = json.loads(kept.read_text()) if kept.is_file() else []
        source = (sources / f"{r['sha256']}.py").read_text(); assert hashlib.sha256(source.encode()).hexdigest() == r['sha256'], r['name']
        now = int(os.environ.get('RELEASE_GATE_GB') or 64); tries = [t for t in tries if (t.get('gate_gb') or 64) >= now]  # with less memory it says nothing of this run
        same = lambda t: not t['error'] and not no_verdict(t) and not r.get('no_verdict') and agrees(r, t['checks'])
        while not any(map(same, tries)) and len(tries) < 2:
            x = await gate(source, r['task'], name=f"{r['name']}-{len(tries)}", run=run, limit=r.get('limit'))
            if x['exit'] is None: broke.append(f"{r['name']}: {x['error'][:200]}"); print('NONE', broke[-1], flush=True); return  # the node's fault: not kept, so the next run asks again
            tries.append({'checks': brief(x['checks']), 'seconds': x['seconds'], 'late': x['late'], 'error': x['error'], 'gate_gb': now})
            tmp = kept.with_suffix('.new'); tmp.write_text(json.dumps(tries)); os.replace(tmp, kept)
            print('ok  ' if same(tries[-1]) else 'DIFF', r['name'], x['seconds'], 's', '' if same(tries[-1]) else json.dumps(tries[-1])[:500], flush=True)
        if r.get('no_verdict'): known.append(f"VARIES or ends without a verdict, not counted ({r['no_verdict']} judges it): {r['name']}: recorded {json.dumps(r['expected'])}, now " + ' and '.join(json.dumps(t['checks']) if t['checks'] else t['error'][:200] for t in tries)); return
        good = [t for t in tries if same(t)]
        if not good:
            wrong[r['name']] = tries  # step.py forgets these rows once the result is stored, so --retry measures them anew
            bad.append(f"{r['name']} ({r['task']}): recorded {r['expected']}, now {tries[-1]['checks'] or tries[-1]['error'][:200]}")
        elif len(tries) > 1: retried.append(r['name'])
        elif tries[0]['checks'] != r['expected']: varied.append(r['name'])
        if tries[-1]['late'] and not r['late']: late.append(r['name'])
    await side_by_side([one(r) for r in rows], int(os.environ['RELEASE_LANES']))
    warnings = [f'{n} differed once and agreed on the second run' for n in retried] + ([f'reach the time limit now and did not before: {" ".join(late)}'] if late else []) + sorted(known)
    finish(not bad and not broke, f'{len(bad)} of {len(rows)} kernels have another result, {len(broke)} got none: ' + ' | '.join(sorted(bad)[:6] + broke[:3]), warnings, broke=not bad, kernels=len(rows), not_counted=known, different=bad, forget=wrong, vary_as_known=varied)


asyncio.run(main())
