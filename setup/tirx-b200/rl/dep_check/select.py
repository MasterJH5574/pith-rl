"""[dep-check] Pick ~100 GPU-passing and ~30 GPU-failing v12o/v12p attention kernels (unique sources)."""
import json, random, shutil
from pathlib import Path
CV = Path('/mnt/weka/shrd/ci/haok/pith-rl/checker-value')
D = Path('/mnt/weka/shrd/ci/haok/pith-rl/dep-check')
S = Path('/mnt/weka/shrd/ci/haok/pith-rl')
TASKS = ('gqa_causal_prefill', 'gqa_prefill_d256', 'gqa_window_attention')
WANT_PASS = {'gqa_causal_prefill': 36, 'gqa_prefill_d256': 34, 'gqa_window_attention': 30}
WANT_FAIL = {'gqa_causal_prefill': 12, 'gqa_prefill_d256': 9, 'gqa_window_attention': 9}
roots = {v: S / f'image-{v}-checkout/workspace/rollout-bench' for v in ('v12o', 'v12p')}
runs = {}
for v, r in roots.items():
    for p in r.iterdir():
        runs[p.name.split('-')[0]] = p
pools = {}
for l in open(CV / 'cands.jsonl'):
    r = json.loads(l)
    if r['ver'] not in roots or r['task'] not in TASKS or r['by'] != 'gpu':
        continue
    kind = 'pass' if r['correct'] else ('fail' if r['fk'] == 'correctness' else None)
    if not kind:
        continue
    src = runs[r['run']] / 'train' / r['ep'] / 'evaluations' / (r['stem'] + '.py')
    if not src.exists():
        continue
    pools.setdefault((kind, r['task']), {}).setdefault(r['sha'], (src, r))
random.seed(7)
spec, meta = [], []
(D / 'kernels').mkdir(exist_ok=True)
for kind, want in (('pass', WANT_PASS), ('fail', WANT_FAIL)):
    for task, n in want.items():
        pool = pools.get((kind, task), {})
        # one kernel per episode at most, to spread over episodes
        by_ep = {}
        for sha, (src, r) in sorted(pool.items()):
            by_ep.setdefault((r['run'], r['ep']), []).append((sha, src, r))
        eps = sorted(by_ep)
        random.shuffle(eps)
        for e in eps:
            random.shuffle(by_ep[e])
        picked = []
        while len(picked) < n and any(by_ep[e] for e in eps):  # round-robin over episodes
            for e in eps:
                if by_ep[e] and len(picked) < n:
                    picked.append(by_ep[e].pop())
        print(kind, task, 'pool', len(pool), 'episodes', len(eps), 'picked', len(picked))
        for sha, src, r in picked:
            name = f'{kind}-{sha[:12]}'
            shutil.copyfile(src, D / 'kernels' / f'{name}.py')
            spec.append(f"{name} {task} {D / 'kernels' / (name + '.py')}")
            meta.append({'name': name, 'kind': kind, 'task': task, 'sha': sha, 'src': str(src), 'run': r['run'],
                         'ver': r['ver'], 'ep': r['ep'], 'stem': r['stem'], 'cases': r['cases']})
(D / 'specs').mkdir(exist_ok=True)
(D / 'specs' / 'corpus.txt').write_text('\n'.join(spec) + '\n')
(D / 'specs' / 'corpus-meta.jsonl').write_text(''.join(json.dumps(m) + '\n' for m in meta))
print(len(spec))
