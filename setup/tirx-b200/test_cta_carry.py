"""Findings of the reduced launch carried in the launch's own ids: python -m unittest test_cta_carry.

Requires the native TIRx/NumSim runtime (the sandbox image). For each seeded defect the gate's
verdict and failure kind must equal the full launch's, every carried finding must name a warp of a
representative CTA of the launch, carry no reduced-function ids, and be a finding the full launch
reports (same kind, kernel line, warp within the CTA, lane and bytes) for that CTA or, when the full
launch's capped list does not reach that CTA, for another CTA of the launch.
"""
from pathlib import Path
import json
import re
import tempfile
import unittest

import numpy as np

from factory_contract import load_kernel
from checker_compat import analyze_ctas, carried_report, normalize_for_checks
from harness_check import check, diagnostic
from test_cta_classes import kernel


def signature(finding, wpc):
    """(kind, sorted sides as (op, line, column, warp in CTA, lane, space, offset, length)), CTAs."""
    d = finding.get('details') or {}
    sides, ctas = [], set()
    for side in [d.get('prior'), d.get('current')] if finding.get('kind') == 'data_race' else [d]:
        op = side.get('operation', side) if isinstance(side, dict) else {}
        src = op.get('source') or {}
        span = src.get('source_span') or {}
        g = op.get('global_warp_id')
        if g is None:  # a shared-memory finding naming only the CTA's allocation
            ctas.add(side.get('allocation'))
        else:
            ctas.add(g // wpc)
        sp = side.get('span') or {}
        sides.append((src.get('op_name'), span.get('line'), span.get('column'), None if g is None else g % wpc,
                      side.get('lane'), side.get('space'), sp.get('byte_offset', side.get('byte_offset')),
                      sp.get('byte_len', side.get('byte_len'))))
    return json.dumps([finding.get('kind'), sorted(sides, key=str)]), ctas


class CarryTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.path = Path(self.tmp.name) / 'kernel.py'

    def test_carried_races_are_full_launch_races_in_launch_ids(self):
        import tirx_harness
        cases = {
            'intra_cta_race': (kernel(BARRIER='pass'), [0]),  # every CTA races; one class
            # CTA 15 skips the barrier: its own class, represented by itself
            'last_cta_race': (kernel(BARRIER='with txl.if_(cta != 15), txl.then_():\n            txl.cuda.cta_sync()'), [0, 15]),
        }
        for name, (source, reps) in cases.items():
            with self.subTest(name):
                self.path.write_text(source)
                func = normalize_for_checks(load_kernel(self.path))[0]
                self.assertEqual(analyze_ctas(func)['reps'], reps)
                inputs = {str(p.name): np.zeros((128, 128), dtype='uint16') for p in func.params}
                gate = check(self.path, 'racecheck')
                self.assertEqual(gate['report']['analysis_normalization']['checked_ctas'], len(reps))
                self.assertTrue(gate['report'].get('carried_from_representatives'))
                fulls = [tirx_harness.racecheck(func, dict(inputs)).to_dict() for _ in range(3)]
                kinds = {diagnostic({'tool': 'racecheck', 'report': f})['failure_kind'] for f in fulls}
                self.assertEqual(kinds, {gate['failure_kind']})
                self.assertEqual({f['verdict'] for f in fulls}, {gate['report']['verdict']})
                full = {}
                for f in fulls:
                    for x in f['findings']:
                        sig, ctas = signature(x, 2)
                        full.setdefault(sig, set()).update(ctas)
                for x in gate['report']['findings']:
                    text = json.dumps(x)
                    self.assertIsNone(re.search(r'op:\d', text), text[:300])
                    sig, ctas = signature(x, 2)
                    self.assertTrue(ctas <= set(reps), (ctas, reps))
                    self.assertIn(sig, full)
                    if ctas & full[sig]:
                        continue
                    # the full launch's list stops before this CTA; the race is still its own
                    self.assertTrue(full[sig], sig)

    def test_untranslatable_findings_fall_back(self):
        plan = {'reps': [3], 'warps_per_cta': 2}
        report = {'verdict': 'error', 'findings': [{'kind': 'deadlock', 'details': {}}]}
        self.assertIsNone(carried_report(report, plan))
        report = {'verdict': 'error', 'findings': [{'kind': 'data_race', 'details': {
            'prior': {'operation': {'global_warp_id': 0}, 'space': 'shared', 'span': {'allocation_id': 0}},
            'current': {'operation': {'global_warp_id': 2}, 'space': 'shared', 'span': {'allocation_id': 0}},
            'overlap': {'allocation_id': 0}}}]}
        self.assertIsNone(carried_report(report, plan))  # warp 2 is outside the one-CTA reduced launch
        report['findings'][0]['details']['current']['operation']['global_warp_id'] = 1
        out = carried_report(report, plan)
        d = out['findings'][0]['details']
        self.assertEqual((d['prior']['operation']['global_warp_id'], d['current']['operation']['global_warp_id']), (6, 7))
        self.assertEqual(d['overlap']['allocation_id'], 3)
        report['findings'][0]['details']['overlap']['allocation_id'] = 5  # not the CTA's own allocation
        self.assertIsNone(carried_report(report, plan))


if __name__ == '__main__':
    unittest.main()
