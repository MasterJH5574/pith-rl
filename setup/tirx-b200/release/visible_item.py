"""visible_item.py: of one task (or size), whether the case that a model can run refuses the wrong results that the graded cases refuse (visible.py). A mistake
that passes it is a failure unless visible-known.json names it: {name: {mistake: why it is accepted}}. A task without wrong results written for it is told."""
import json, os
from runtime import HERE, OUT, finish
import visible

name = os.environ['RELEASE_ONLY']; module = next(m for m, n in visible.references().items() if n == name)
if visible.mistakes(module) is None: finish(True, warnings=['nobody wrote wrong kernels for this size: wrong_values/ has none'], none=True)
r = visible.one(module, 2); known = json.loads((HERE / 'visible-known.json').read_text()).get(name, {})
new = {m: c for m, c in r['passes'].items() if m not in known}; bad = r['broken'] + [f'{m}: the visible case accepts it, {", ".join(c)} refuse it' for m, c in new.items()]
finish(not bad, ' | '.join(bad), [f'known: the visible case accepts {m} ({known[m]})' for m in r['passes'] if m in known], caught=len(r['caught']), passes=r['passes'], accepted=r['accepted'], case=r['visible_case'])
