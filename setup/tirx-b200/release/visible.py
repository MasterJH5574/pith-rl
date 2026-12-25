"""visible.py OUT.json [MODULE...]: which wrong kernels pass the visible case of their task (the one case a model can run) in this checkout, and are
refused by the graded cases. wrong_values/ holds them as values, so nothing here needs a GPU, an image or a kernel. For every size of every active task:
  caught    the visible case refuses the mistake
  passes    the visible case accepts it and a graded case refuses it: a model can believe that such a kernel is correct
  accepted  no case refuses it: within the task's tolerance, not a wrong kernel
The correct values must pass everything, else the row itself is broken. W=<processes> (default 4). Exit 1 only when a row is broken: which mistakes may pass
is a decision, not a rule yet. release/visible-known.json, when there, names those accepted by a decision."""
import importlib, json, multiprocessing, os, sys, time
from pathlib import Path

HERE = Path(__file__).resolve().parent
SETUP = HERE.parent
sys.path[:0] = [str(SETUP), str(HERE / 'wrong_values')]
job = {}


def references():
    """{module of the size's reference: TASK or TASK:SIZE} of the active tasks."""
    out = {}
    for name in json.loads((SETUP / 'tasks/index.json').read_text())['tasks']:
        task = json.loads((SETUP / f'tasks/{name}.json').read_text())
        for label, shape in task['shapes'].items():
            if task['status'] == 'active':
                out[Path(shape['reference']).stem] = name if label == task['default_shape'] else f'{name}:{label}'
    return out


def mistakes(module):
    """(kern, names) for the reference module, or None when nobody wrote wrong kernels for it."""
    o = importlib.import_module(module)
    for name in ('vc_misc', 'vc_attn', 'vc_delta', 'vc_nvq', 'vc_gemm'):
        m = importlib.import_module(name)
        if module in m.J:
            if name != 'vc_gemm': return o, *m.J[module](o)
            kern, names = m.J[module]
            return o, kern or m.k_bf(o), names
    return None


def ask(at):
    """(mistake, case, accepted?, what)"""
    o, kern, cases, expected = job['o'], job['kern'], job['cases'], job['expected']
    mistake, case = at
    inputs = cases[case]
    try:
        r = o.assess(inputs, {**inputs, **kern(inputs, mistake)}, expected[case])
        return mistake, case, bool(r['ok']), r.get('failed_elements')
    except Exception as error:
        return mistake, case, None, f'{type(error).__name__}: {error}'[:200]


def one(module, workers):
    o, kern, names = mistakes(module)
    began = time.time(); label, visible = o.numsim_case()
    job.update(o=o, kern=kern, cases={'VISIBLE': visible}, expected={'VISIBLE': o.reference(visible)})
    pool = lambda todo: multiprocessing.get_context('fork').Pool(min(workers, len(todo)))
    with pool(range(len(names) + 1)) as p: rows = p.map(ask, [(n, 'VISIBLE') for n in [None, *names]], chunksize=1)
    out = {'visible_case': label, 'broken': [], 'caught': [], 'passes': {}, 'accepted': []}
    survivors = [m for m, _, ok, _ in rows if ok]
    out['broken'] += [f'{m or "CORRECT"}: {what}' for m, _, ok, what in rows if ok is None or (m is None and not ok)]
    out['caught'] = [m for m, _, ok, _ in rows if ok is False and m is not None]
    refused = {m: [] for m in survivors}
    for name, inputs in o.cases(int(os.environ.get('SEED', '11'))):  # one case at a time: they are large
        job['cases'], job['expected'] = {name: inputs}, {name: o.reference(inputs)}
        with pool(survivors) as p:
            for m, case, ok, what in p.map(ask, [(m, name) for m in survivors], chunksize=1):
                if ok is None: out['broken'].append(f'{m or "CORRECT"} in {case}: {what}')
                elif not ok: refused[m].append(case)
    if refused.pop(None, None): out['broken'].append('CORRECT is refused by a graded case')
    out['passes'] = {m: c for m, c in refused.items() if c}; out['accepted'] = [m for m, c in refused.items() if not c]
    out['seconds'] = round(time.time() - began)
    return out


def main(out, *only):
    out, workers = Path(out), int(os.environ.get('W', '4'))
    known = json.loads(p.read_text()) if (p := HERE / 'visible-known.json').is_file() else {}
    results = json.loads(out.read_text()) if out.is_file() else {}
    for module, name in references().items():
        if only and module not in only or module in results: continue
        if mistakes(module) is None: results[module] = {'name': name, 'none': True}; print(name, 'NO WRONG KERNELS WRITTEN', flush=True)
        else:
            r = {'name': name, **one(module, workers)}; results[module] = r
            print(f"{name}: {len(r['caught'])} caught, {len(r['passes'])} pass, {len(r['accepted'])} accepted by every case, {len(r['broken'])} broken, {r['seconds']} s", flush=True)
            for m, c in r['passes'].items(): print(f"  PASSES {m} | refused by {', '.join(c)}{' | known' if m in known.get(name, []) else ''}", flush=True)
            for b in r['broken']: print('  BROKEN', b, flush=True)
        tmp = out.with_suffix('.new'); tmp.write_text(json.dumps(results, indent=1) + '\n'); os.replace(tmp, out)
    return int(any(r.get('broken') for r in results.values()))


if __name__ == '__main__':
    sys.exit(main(*sys.argv[1:]))
