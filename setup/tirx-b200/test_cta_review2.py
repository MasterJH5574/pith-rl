"""Round 2 review probes: python -m unittest test_cta_review2 (sandbox image)."""
import json
import traceback
import unittest

import numpy as np

from checker_compat import analyze_ctas, representative_check
from harness_check import check, diagnostic
from test_cta_review import HEAD, Probe, emit, fill

# A float8x4 view of C (4-byte elements the analysis sizes as 1 byte) and a plain bf16 store to C.
# Thread 0 of CTA c writes bytes [64c+4, 64c+8) through the view and [16c+4, 16c+6) directly:
# CTAs 1 and 4 both write bytes 68-69 (a cross-CTA race); CTA 0 alone is clean.
F8RACE = HEAD + '''    word = txl.local_scalar("uint32")
    half = txl.local_scalar("uint16")
    Cv = txl.decl_tensor((8192,), "DT", data=txl.reinterpret(C.data, ty=txl.Ptr("DT")))
    with txl.if_(tid == 0), txl.then_():
        txl.ptx.ld.global_.nc.b32(word, A.ptr_to([cta * 8, 0]))
        txl.ptx.ld.global_.nc.b16(half, A.ptr_to([cta * 8, 2]))
        txl.ptx.st.global_.b32(Cv.ptr_to([cta * 16 + 1]), word)
        txl.ptx.st.global_.b16(C.ptr_to([0, cta * 8 + 2]), half)
'''

# Producer and consumer warps on one CTA mbarrier; the producer re-fills and re-arrives (a second
# phase the consumer's parity-0 wait does not cover). ROLES picks which warp produces.
MB = HEAD + '''    pool = txl.smem_pool()
    bar = pool.alloc((1,), "uint64")
    s = pool.alloc((32,), "uint16")
    word = txl.local_scalar("uint16")
    with txl.if_(tid == 0), txl.then_():
        txl.ptx.mbarrier.init.shared.b64(bar.ptr_to([0]), txl.uint32(32))
        txl.ptx.fence.mbarrier_init.release.cluster()
    txl.cuda.cta_sync()
    with txl.if_(PRODUCER), txl.then_():
        txl.ptx.ld.global_.nc.b16(word, A.ptr_to([cta * 2, tid % 32]))
        txl.ptx.st.shared.b16(s.ptr_to([tid % 32]), word)
        txl.ptx.mbarrier.arrive.shared.b64(bar.ptr_to([0]), txl.uint32(1))
        EXTRA
        txl.ptx.st.shared.b16(s.ptr_to([tid % 32]), word)
        txl.ptx.mbarrier.arrive.shared.b64(bar.ptr_to([0]), txl.uint32(1))
    with txl.if_(CONSUMER), txl.then_():
        txl.cuda.mbarrier_wait(bar.ptr_to([0]), txl.int32(0))
        txl.ptx.ld.shared.b16(word, s.ptr_to([tid % 32]))
        txl.ptx.st.global_.b16(C.ptr_to([cta * 2, tid % 32]), word)
'''
P0 = {'PRODUCER': 'tid < 32', 'CONSUMER': 'tid >= 32'}
P1 = {'PRODUCER': 'tid >= 32', 'CONSUMER': 'tid < 32'}
EXTRA = '\n        '.join(['txl.ptx.st.shared.b16(s.ptr_to([tid % 32]), word)'] * 6)


def kinds(report):
    return sorted({str(f.get('kind')) for f in report.get('findings') or []})


class Review2(Probe):
    def test_float8_vector_view_cross_cta_race(self):
        for dt in ('float8_e4m3fnx4', 'float8_e5m2x4'):
            self.compare('f8race-' + dt, fill(F8RACE, {'GRID': '16', 'DT': dt}))

    def test_mbarrier_schedule_dependence(self):
        import tirx_harness
        cases = {'p0': P0, 'p1': P1, 'p0_extra': {**P0, 'EXTRA': EXTRA}, 'p1_extra': {**P1, 'EXTRA': EXTRA}}
        for name, change in cases.items():
            for grid in ('64',):
                source = fill(MB, {'GRID': grid, 'EXTRA': 'pass', **change})
                try:
                    func = self.normalized(source)
                    plan = analyze_ctas(func)
                    inputs = {str(p.name): np.zeros((128, 128), dtype='uint16') for p in func.params}
                    for mode in ('synccheck', 'racecheck'):
                        reduced, full = [], []
                        for _ in range(4):
                            import checker_compat
                            r = representative_check(mode, func, dict(inputs), {})
                            reduced.append(None if r is None else (r.get('verdict'), kinds(r), len(r.get('findings') or [])))
                            f = getattr(tirx_harness, mode)(func, dict(inputs)).to_dict()
                            full.append((f.get('verdict'), kinds(f), len(f.get('findings') or [])))
                        self.path.write_text(source)
                        gate = check(self.path, mode)
                        emit(f'mb-{name}-g{grid}-{mode}', classes=plan['classes'], reduced=reduced, full=full,
                             gate=(gate.get('failure_kind'), (gate.get('report') or {}).get('verdict'),
                                   ((gate.get('report') or {}).get('analysis_normalization') or {}).get('checked_ctas')))
                except Exception:
                    emit(f'mb-{name}', exception=traceback.format_exc()[-1500:])


if __name__ == '__main__':
    unittest.main()
