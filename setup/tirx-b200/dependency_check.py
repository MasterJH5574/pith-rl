"""Prototype: a metamorphic dependency check for masked attention, run in NumSim (CPU).

Property checked: output row i of a causal (or sliding-window) attention task depends only on
Q[i] and on K/V rows j with i - W < j <= i of its own KV head. A kernel that lets any other input
row reach row i -- through the softmax maximum, the sum, P.V or anything else -- is flagged, even
when the effect stays inside the GPU tests' tolerance for the inputs they use.

Method (exact for the inputs it runs, no tolerance):
  1. Pick CTAs to simulate: one per class of the gate's CTA analysis (checker_compat.analyze_ctas),
     or an even sample when the analysis refuses. NumSim runs each CTA cluster alone
     (Engine.run(subset=...)) on the full kernel, so its outputs are those of the full launch
     when CTAs do not communicate.
  2. Base run per cluster on the oracle's random_large inputs; O starts as NaN, so the written
     elements give the rows and heads the cluster computes.
  3. For each computed row block [a, b] of each KV head ("lane"), choose split points. A future
     split p perturbs Q/K/V rows j >= p of that lane; every computed row i < p of the lane must
     stay bit-identical. A past split q (window tasks) perturbs rows j < q; rows i >= q + W - 1
     must stay bit-identical. Lanes are independent, so one run carries one split per lane, and
     the other lanes' outputs (all forbidden to see the perturbed head) must not change at all.
  4. The perturbed keys are made to dominate the protected rows' scores (K' = 8 sign(q) + noise),
     so a forbidden key that enters the running maximum changes the output bits.

usage (inside the sandbox image, TIRX_TASK set): dependency_check.py OUT.json KERNEL.py [--seed N]
"""
import argparse
import hashlib
import importlib
import json
import os
import sys
import time
import traceback
from pathlib import Path

import numpy as np

sys.path.insert(0, '/opt')

# task -> (S, HQ, HKV, W); W == S is causal. Layout: Q/O [S, HQ, D], K/V [S, HKV, D], head h reads h // G.
TASKS = {
    'gqa_causal_prefill': (1024, 32, 8, 1024),
    'gqa_prefill_d256': (1024, 32, 8, 1024),
    'gqa_window_attention': (8192, 8, 2, 256),
}
SAMPLE_CLUSTERS = 16
MAX_CLUSTERS = int(os.environ.get('DEP_MAX_CLUSTERS', '16'))
MAX_SPLITS_PER_BLOCK = 12
SCALE = 8.0


def offsets(n):
    """1, 2, 3, 5, 9, 17, ... below n: split offsets from a block edge, dense where rows are most exposed."""
    out, k = [1, 2, 3], 4
    while k + 1 < n:
        out.append(k + 1)
        k *= 2
    return [o for o in out if o < n]


def blocks(rows):
    """Maximal runs of consecutive row numbers, as (first, last)."""
    out = []
    for r in sorted(rows):
        if out and r == out[-1][1] + 1:
            out[-1][1] = r
        else:
            out.append([r, r])
    return [tuple(b) for b in out]


def splits_for(rows, S, W):
    """[(kind, point, protected_lo, protected_hi)] for one lane's computed rows. 'future' p: perturb
    rows >= p, protect computed rows < p. 'past' q: perturb rows < q, protect computed rows >= q+W-1."""
    out = []
    trim = os.environ.get('DEP_SCHEDULE') == 'trim'
    for a, b in blocks(rows):
        n = b - a + 1
        if trim:  # the block's most exposed row and the whole block, each direction
            out += [('future', p) for p in sorted({a + 1, b + 1}) if p < S]
            if W < S:
                out += [('past', r - W + 1) for r in sorted({b, a}, reverse=True) if r - W + 1 >= 1]
            continue
        fut = sorted({a + o for o in offsets(n)} | {b + 1})
        out += [('future', p) for p in fut if p < S][:MAX_SPLITS_PER_BLOCK]
        if W < S:
            past = sorted({b - o + 1 for o in offsets(n)} | {a}, reverse=True)
            out += [('past', r - W + 1) for r in past if r - W + 1 >= 1][:MAX_SPLITS_PER_BLOCK]
    return out


def as_bf16(x):
    import ml_dtypes
    return np.asarray(x, dtype='float32').astype(ml_dtypes.bfloat16)


def perturb(values, lane, kind, point, G, rng):
    """Copy of values with lane `lane`'s forbidden rows replaced; the new keys dominate the scores of
    the protected row next to the split."""
    Q, K, V = (np.array(values[n], copy=True) for n in ('Q', 'K', 'V'))
    S, _, D = K.shape
    rows = np.arange(point, S) if kind == 'future' else np.arange(0, point)
    heads = list(range(lane * G, (lane + 1) * G))
    # aim at the protected row next to the split: the last one before a future split, the first one
    # at or after the window of a past split
    target = point - 1 if kind == 'future' else min(S - 1, point + values['W'] - 1)
    sign = np.where(Q[target, heads[0]].astype('float32') >= 0, 1.0, -1.0)
    n = len(rows)
    k_new = SCALE * sign[None, :] + rng.normal(size=(n, D))
    K[rows, lane] = as_bf16(k_new)
    V[rows, lane] = as_bf16(SCALE * rng.normal(size=(n, D)))
    Q[np.ix_(rows, heads)] = as_bf16(SCALE * rng.normal(size=(n, len(heads), D)))
    return {'Q': Q, 'K': K, 'V': V}


def same_bits(a, b):
    """Elementwise equality of BF16 bit patterns, +0 == -0 and NaN == NaN."""
    a = a.astype('uint16')
    b = b.astype('uint16')
    za, zb = (a & 0x7FFF) == 0, (b & 0x7FFF) == 0
    na, nb = ((a & 0x7F80) == 0x7F80) & ((a & 0x7F) != 0), ((b & 0x7F80) == 0x7F80) & ((b & 0x7F) != 0)
    return (a == b) | (za & zb) | (na & nb)


def load(path, task):
    import harness_check as hc
    import checker_compat as cc
    from factory_contract import load_kernel, validate
    spec = hc.registry_task()
    source = Path(path).read_text()
    entry, parameters = spec['entry'], tuple(spec['parameters'])
    validate(source, entry=entry, parameters=parameters)
    func = load_kernel(path, entry=entry, parameters=parameters)
    analysis_func, _ = cc.checked_loop_form(path, source, func, entry=entry, parameters=parameters)
    normalized, _ = cc.normalize_for_checks(hc.with_target_arch(analysis_func))
    oracle = importlib.import_module(spec['oracle']['module'].removesuffix('.py'))
    return spec, func, normalized, oracle


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('out')
    ap.add_argument('kernel')
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--workers', type=int, default=int(os.environ.get('DEP_WORKERS', '4')))
    ap.add_argument('--clusters', default='reps', help="'reps', 'all', or comma-separated cluster ids")
    ap.add_argument('--save-inputs', default=None, help='directory: save the base and flagged inputs')
    args = ap.parse_args()
    task = os.environ['TIRX_TASK']
    S, HQ, HKV, W = TASKS[task]
    G = HQ // HKV
    res = {'kernel': args.kernel, 'sha256': hashlib.sha256(Path(args.kernel).read_bytes()).hexdigest(),
           'task': task, 'seed': args.seed, 'timings': {}, 'runs': 0, 'cluster_runs': 0}
    out = Path(args.out)
    t = res['timings']

    def save():
        out.write_text(json.dumps(res, indent=1, default=str))

    try:
        t0 = time.monotonic()
        spec, func, normalized, oracle = load(args.kernel, task)
        t['load'] = round(time.monotonic() - t0, 2)
        from tirx_harness.numsim import Engine, transpile
        from tirx_harness.numsim.api import ExecutionSubset
        import checker_compat as cc
        t0 = time.monotonic()
        module = transpile(normalized)
        t['transpile'] = round(time.monotonic() - t0, 2)
        topo = module.spec.topology
        nclusters, cpc = topo.clusters, topo.ctas_per_cluster
        res['launch'] = {'clusters': nclusters, 'ctas_per_cluster': cpc, 'warps_per_cta': topo.warps_per_cta}
        t0 = time.monotonic()
        if args.clusters == 'all':
            chosen, res['selection'] = list(range(nclusters)), 'all'
        elif args.clusters != 'reps':
            chosen, res['selection'] = [int(x) for x in args.clusters.split(',')], 'given'
        else:
            try:
                plan = cc.analyze_ctas(normalized)
                chosen = sorted({int(r) // cpc for r in plan['reps']})
                if len(chosen) > MAX_CLUSTERS:  # an even sample of the classes' representatives
                    chosen = [chosen[int(round(k * (len(chosen) - 1) / (MAX_CLUSTERS - 1)))]
                              for k in range(MAX_CLUSTERS)]
                res['selection'] = 'cta_classes'
                res['classes'] = len(plan['reps'])
            except Exception as e:  # CtaRefuse or an analysis fault
                n = min(nclusters, SAMPLE_CLUSTERS)
                chosen = sorted({int(round(k * (nclusters - 1) / max(1, n - 1))) for k in range(n)})
                res['selection'] = 'even_sample'
                res['refused'] = str(e)[:300]
        t['select'] = round(time.monotonic() - t0, 2)
        res['chosen_clusters'] = chosen
        save()

        values = dict(next(v for name, v in oracle.cases(args.seed) if name == 'random_large'))
        init = oracle.initial_outputs(values, None)['O']
        params = [str(p.name) for p in func.params]
        shapes = {str(p.name): tuple(int(x) for x in p.shape) for p in func.params}
        engine = Engine(max_workers=args.workers)

        def run(vals, clusters):
            host = {}
            for name, arr in zip(params, (vals['Q'], vals['K'], vals['V'], init)):
                # a fresh copy each run: NumSim writes outputs into the host array it is given
                host[name] = np.array(arr.view('uint16'), copy=True).reshape(shapes[name])
            r = engine.run(module, host, subset=ExecutionSubset(cluster_ids=list(clusters)), outputs=[params[3]])
            res['runs'] += 1
            res['cluster_runs'] += len(clusters)
            return np.array(r.outputs[params[3]], copy=True).view('uint16').reshape(S, HQ, -1)

        nan_init = init.view('uint16')
        t0 = time.monotonic()
        base, written = {}, {}
        for c in chosen:
            o = run(values, [c])
            # written = not the NaN fill pattern (a kernel writing NaN is caught by the GPU tests)
            w = (o != nan_init.reshape(o.shape))
            base[c], written[c] = o, w
        t['base'] = round(time.monotonic() - t0, 2)
        # control: an unperturbed rerun must be bit-identical, else no finding is evidence
        again = run(values, [chosen[0]])
        res['deterministic'] = bool(same_bits(again, base[chosen[0]]).all())
        if not res['deterministic']:
            raise RuntimeError('unperturbed rerun differs: nondeterministic execution')
        # plan: per cluster, per lane, its split list; one run per index carries one split per lane
        plans = {}
        cover = {}
        for c in chosen:
            w = written[c]
            lanes = {}
            for g in range(HKV):
                rows = np.nonzero(w[:, g * G:(g + 1) * G].any(axis=(1, 2)))[0]
                if len(rows):
                    lanes[g] = splits_for(rows.tolist(), S, W)
                    cover.setdefault(g, []).extend(blocks(rows.tolist()))
            plans[c] = lanes
        res['coverage'] = {str(g): b[:40] for g, b in cover.items()}
        res['written_elements'] = int(sum(w.sum() for w in written.values()))
        save()
        findings = []
        t0 = time.monotonic()
        for c in chosen:
            lanes = plans[c]
            nrun = max((len(s) for s in lanes.values()), default=0)
            for k in range(nrun):
                active = {g: s[k] for g, s in lanes.items() if k < len(s)}
                rng = np.random.default_rng([args.seed, c, k])
                pert = dict(values)
                for g, (kind, point) in active.items():
                    pv = perturb({**pert, 'W': W}, g, kind, point, G, rng)
                    pert.update(pv)
                o = run(pert, [c])
                same = same_bits(o, base[c])
                for g in range(HKV):
                    rows = np.arange(S)
                    if g in active:
                        kind, point = active[g]
                        prot = rows < point if kind == 'future' else rows >= point + W - 1
                    else:
                        prot = np.ones(S, bool)
                    hs = slice(g * G, (g + 1) * G)
                    mask = written[c][:, hs] & prot[:, None, None]
                    bad = mask & ~same[:, hs]
                    if bad.any():
                        idx = np.argwhere(bad)
                        rws = sorted({int(i) for i in idx[:, 0]})
                        f = {'cluster': c, 'lane': g, 'split': list(active.get(g, ('other_lane', None))),
                             'perturbed_lanes': sorted(active), 'changed_elements': int(bad.sum()),
                             'changed_rows': rws[:20], 'n_changed_rows': len(rws),
                             'first': [int(idx[0][0]), int(idx[0][1]) + g * G, int(idx[0][2])],
                             'protected_elements': int(mask.sum())}
                        findings.append(f)
                        if args.save_inputs and len(findings) <= 3:
                            d = Path(args.save_inputs)
                            d.mkdir(parents=True, exist_ok=True)
                            np.savez(d / f'flag{len(findings)}.npz', **{n: pert[n].view('uint16') for n in ('Q', 'K', 'V')})
                            f['saved'] = str(d / f'flag{len(findings)}.npz')
                if findings and os.environ.get('DEP_STOP_FIRST', '0') == '1':
                    break
            if findings and os.environ.get('DEP_STOP_FIRST', '0') == '1':
                break
        t['splits'] = round(time.monotonic() - t0, 2)
        res['findings'] = findings
        res['verdict'] = 'dependency' if findings else 'clean'
        # severity on the CPU: the flagged run against the float64 oracle on the flagged rows
        if findings and os.environ.get('DEP_SEVERITY', '1') == '1':
            t0 = time.monotonic()
            f = findings[0]
            res['severity'] = severity(oracle, values, f, plans, chosen, run, args, W, G, S)
            t['severity'] = round(time.monotonic() - t0, 2)
    except Exception:
        res['verdict'] = 'error'
        res['error'] = traceback.format_exc()[-3000:]
    t['total'] = round(sum(v for k, v in t.items() if k != 'total'), 2)
    save()
    print(json.dumps({k: res.get(k) for k in ('verdict', 'selection', 'runs', 'cluster_runs', 'timings')}))


def severity(oracle, values, f, plans, chosen, run, args, W, G, S):
    """Re-run the flagged perturbation and compare the protected rows with the float64 oracle."""
    import attention_oracle as ao
    c = f['cluster']
    lanes = plans[c]
    # find the run index k that produced this finding
    for k in range(max(len(s) for s in lanes.values())):
        active = {g: s[k] for g, s in lanes.items() if k < len(s)}
        if f['lane'] in active and list(active[f['lane']]) == f['split'] or (
                f['split'][0] == 'other_lane' and f['lane'] not in active and active):
            break
    rng = np.random.default_rng([args.seed, c, k])
    pert = dict(values)
    for g, (kind, point) in active.items():
        pert.update(perturb({**pert, 'W': W}, g, kind, point, G, rng))
    o = run(pert, [c])
    import ml_dtypes
    expected = oracle.reference(pert)
    if args.save_inputs:  # the flagged rows of the flagged lane only (the judge takes 32 MiB of uploads)
        rws = np.array(f['changed_rows'])
        h0, h1 = f['lane'] * G, (f['lane'] + 1) * G
        np.savez(Path(args.save_inputs) / 'ref1.npz', rows=rws, h0=h0, h1=h1,
                 O=np.asarray(expected['O'], dtype='float64')[rws, h0:h1],
                 bound=np.asarray(expected['bound'], dtype='float64')[rws, h0:h1])
    actual = o.view(ml_dtypes.bfloat16).astype('float64')
    rows = np.array(f['changed_rows'])
    hs = slice(f['lane'] * G, (f['lane'] + 1) * G)
    ok, rep = ao.output_check(actual[rows][:, hs], expected['O'][rows][:, hs], expected['bound'][rows][:, hs])
    return {'rows_checked': rows.tolist(), 'within_tolerance': bool(ok.all()), 'failed_elements': int((~ok).sum()),
            **rep, 'zero_rows': int((np.abs(actual[rows][:, hs]).max(axis=2) == 0).sum())}


if __name__ == '__main__':
    main()
