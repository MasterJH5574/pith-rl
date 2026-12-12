"""Representative-CTA checking keeps every verdict: python -m unittest test_cta_classes.

Requires the native TIRx/NumSim runtime (the sandbox image), not CI. Each kernel is checked through
harness_check (which may check one CTA per class) and directly on the full launch; the verdicts must
agree, and the seeded bugs must stay visible.
"""
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from factory_contract import load_kernel
import checker_compat
from checker_compat import CtaRefuse, analyze_ctas, normalize_for_checks, representative_check
from harness_check import check

# Each of GRID CTAs copies one row of A to C through shared memory, 64 threads, two column halves.
TILED = '''import tirx_kernels.tirx_lite as txl


@txl.kernel()
def gemm(
    A: txl.Tensor((128, 128), "bfloat16"),
    B: txl.Tensor((128, 128), "bfloat16"),
    C: txl.Tensor((128, 128), "bfloat16"),
):
    txl.device_entry(launch=txl.cuda.LaunchConfig(grid=16, block=64))
    tid = txl.cast(txl.thread_id(), "int64")
    cta = txl.cast(txl.cta_id(), "int64")
    pool = txl.smem_pool()
    s = pool.alloc((64,), "uint16")
    word = txl.local_scalar("uint16")
    for k in range(2):
        txl.ptx.ld.global_.nc.b16(word, A.ptr_to([ROW, tid + 64 * k]))
        txl.ptx.st.shared.b16(s.ptr_to([tid]), word)
        BARRIER
        txl.ptx.ld.shared.b16(word, s.ptr_to([(tid + 1) % 64]))
        txl.ptx.st.global_.b16(C.ptr_to([ROW, tid + 64 * k]), word)
        txl.cuda.cta_sync()
'''
CLEAN = {'ROW': 'cta * 8', 'BARRIER': 'txl.cuda.cta_sync()'}


def kernel(**changes):
    source = TILED
    for name, value in {**CLEAN, **changes}.items():
        source = source.replace(name, value)
    return source


class CtaClassTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.path = Path(self.tmp.name) / 'kernel.py'

    def normalized(self, source):
        self.path.write_text(source)
        return normalize_for_checks(load_kernel(self.path))[0]

    def full(self, func):
        import tirx_harness
        inputs = {str(p.name): np.zeros((128, 128), dtype='uint16') for p in func.params}
        return {mode: getattr(tirx_harness, mode)(func, inputs).to_dict()['verdict'] for mode in ('synccheck', 'racecheck')}

    def gate(self, source):
        """harness_check's verdicts and how many CTAs each check covered."""
        self.path.write_text(source)
        out = {}
        for mode in ('synccheck', 'racecheck'):
            result = check(self.path, mode)
            norm = result['report'].get('analysis_normalization', {})
            out[mode] = (result['report']['verdict'], norm.get('checked_ctas'))
        return out

    def test_clean_tiles_check_one_cta_and_stay_clean(self):
        plan = analyze_ctas(self.normalized(kernel()))
        self.assertEqual((plan['classes'], plan['max_class'], plan['reps']), (1, 16, [0]))
        self.assertEqual(self.gate(kernel()), {'synccheck': ('clean', 1), 'racecheck': ('clean', 1)})
        self.assertEqual(self.full(self.normalized(kernel())), {'synccheck': 'clean', 'racecheck': 'clean'})

    def test_seeded_bugs_keep_their_full_launch_verdict(self):
        # name: (source, how many CTAs the gate's checks cover: all 16 when the analysis refuses)
        cases = {
            # a shared-memory race inside every CTA: one representative shows it
            'intra_cta_race': (kernel(BARRIER='pass'), 1),
            # only the last CTA skips the barrier: a class of its own, and its representative shows it
            'last_cta_race': (kernel(BARRIER='with txl.if_(cta != 15), txl.then_():\n            txl.cuda.cta_sync()'), 2),
            # two CTAs write the same row, a race only between CTAs: the analysis refuses
            'cross_cta_race': (kernel(ROW='cta // 2 * 8'), None),
            # only the last CTA's row is outside C: the analysis refuses
            'last_cta_out_of_bounds': (kernel(ROW='cta * 8 + 8'), None),
        }
        for name, (source, checked) in cases.items():
            with self.subTest(name):
                gate, full = self.gate(source), self.full(self.normalized(source))
                self.assertEqual({m: v for m, (v, _) in gate.items()}, full)
                self.assertNotEqual(full['racecheck'], 'clean')
                self.assertEqual(gate['racecheck'][1], checked)

    def test_refusals(self):
        refused = {
            'cross_cta_race': (kernel(ROW='cta // 2 * 8'), 'share written bytes'),
            'out_of_bounds': (kernel(ROW='cta * 8 + 8'), 'outside'),
            'per_cta_rows': (kernel(BARRIER='txl.cuda.cta_sync()\n        x = txl.local_scalar("int64", cta)'), 'shares a class'),
        }
        for name, (source, reason) in refused.items():
            with self.subTest(name):
                try:
                    plan = analyze_ctas(self.normalized(source))
                except CtaRefuse as error:
                    if reason:
                        self.assertIn(reason, str(error))
                else:
                    # A CTA-dependent value outside an address makes every CTA its own class.
                    self.assertIsNone(reason, plan)
                    self.assertEqual(plan['classes'], 16)

    def test_nonzero_inputs_and_analysis_faults_check_the_full_launch(self):
        func = self.normalized(kernel())
        inputs = {str(p.name): np.zeros((128, 128), dtype='uint16') for p in func.params}
        self.assertIsNotNone(representative_check('racecheck', func, dict(inputs), {}))
        inputs['A'][3, 3] = 1
        self.assertIsNone(representative_check('racecheck', func, inputs, {}))
        inputs['A'][3, 3] = 0
        with patch('checker_compat.analyze_ctas', side_effect=RuntimeError('bug')):
            self.assertIsNone(representative_check('racecheck', func, inputs, {}))

    def test_scaled_search_usage_must_fit_the_limits(self):
        from checker_compat import _within_limits
        report = {'native': {'coverage': {'resource_usage': {'total_events': 10, 'wall_time_ms': 100},
                                          'resource_limits': {'max_total_events': 1000, 'max_wall_time_ms': 30000}}}}
        self.assertTrue(_within_limits(report, 100))
        self.assertFalse(_within_limits(report, 301))
        # A clean result's effect journal is summarized, never over its limit; with findings it counts.
        report['native']['coverage']['resource_usage']['diagnostic_bytes'] = 10 ** 6
        report['native']['coverage']['resource_limits']['max_diagnostic_bytes'] = 16 * 2 ** 20
        self.assertFalse(_within_limits(report, 100))
        self.assertTrue(_within_limits({**report, 'verdict': 'clean'}, 100))
        report['native']['coverage']['resource_usage']['new_counter'] = 1
        self.assertFalse(_within_limits(report, 1))
        self.assertTrue(_within_limits({'native': {}}, 1000))


class DisjointTests(unittest.TestCase):
    def test_overlap_only_between_ctas(self):
        ok = (np.array([0, 4, 100, 104, 8, 12, 108, 112]), np.array([0, 0, 0, 0, 1, 1, 1, 1]))
        checker_compat._disjoint_across_ctas(*ok, 4, 'C')
        checker_compat._disjoint_across_ctas(np.array([0, 0, 4]), np.array([0, 0, 1]), 4, 'C')
        for starts, owners in (([0, 4, 6], [0, 0, 1]), ([0, 0], [0, 1]), ([8, 0, 100, 2], [0, 0, 1, 2])):
            with self.assertRaises(CtaRefuse):
                checker_compat._disjoint_across_ctas(np.array(starts), np.array(owners), 4, 'C')


if __name__ == '__main__':
    unittest.main()
