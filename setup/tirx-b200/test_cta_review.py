"""Adversarial review probes for the cta-zero-loads reduction: python -m unittest test_cta_review.

Requires the sandbox image. Each probe prints a REVIEW json line with the reduced and full results.
"""
from pathlib import Path
import json
import tempfile
import traceback
import unittest

import numpy as np

from factory_contract import load_kernel
import checker_compat
from checker_compat import CtaRefuse, analyze_ctas, normalize_for_checks, representative_check
from harness_check import check, diagnostic

HEAD = '''import tirx_kernels.tirx_lite as txl


@txl.kernel()
def gemm(
    A: txl.Tensor((128, 128), "bfloat16"),
    B: txl.Tensor((128, 128), "bfloat16"),
    C: txl.Tensor((128, 128), "bfloat16"),
):
    txl.device_entry(launch=txl.cuda.LaunchConfig(grid=GRID, block=64))
    tid = txl.cast(txl.thread_id(), "int64")
    cta = txl.cast(txl.cta_id(), "int64")
'''

# A float8 vector view of C: the analysis sizes its elements as 1 byte, the engine as 4.
F8VIEW = HEAD + '''    word = txl.local_scalar("uint32")
    Cv = txl.decl_tensor((32768,), "DT", data=txl.reinterpret(C.data, ty=txl.Ptr("DT")))
    txl.ptx.ld.global_.nc.b32(word, A.ptr_to([cta * 8, tid * 2]))
    txl.ptx.st.global_.b32(Cv.ptr_to([cta * 2048 + tid]), word)
'''

# Producer warp 0 fills shared memory and arrives on a CTA mbarrier; warp 1 waits and copies out.
MBAR = HEAD + '''    pool = txl.smem_pool()
    bar = pool.alloc((1,), "uint64")
    s = pool.alloc((32,), "uint16")
    word = txl.local_scalar("uint16")
    with txl.if_(tid == 0), txl.then_():
        txl.ptx.mbarrier.init.shared.b64(bar.ptr_to([0]), txl.uint32(32))
        txl.ptx.fence.mbarrier_init.release.cluster()
    txl.cuda.cta_sync()
    with txl.if_(tid < 32), txl.then_():
        for k in range(WORK):
            txl.ptx.ld.global_.nc.b16(word, A.ptr_to([cta * 2, tid + 32 * (k % 4)]))
        txl.ptx.st.shared.b16(s.ptr_to([tid]), word)
        txl.ptx.mbarrier.arrive.shared.b64(bar.ptr_to([0]), txl.uint32(1))
        SECOND
    with txl.if_(tid >= 32), txl.then_():
        WAIT
        txl.ptx.ld.shared.b16(word, s.ptr_to([tid - 32]))
        txl.ptx.st.global_.b16(C.ptr_to([cta * 2, tid - 32]), word)
'''
MBAR_BASE = {'GRID': '64', 'WORK': '8', 'SECOND': 'pass',
             'WAIT': 'txl.cuda.mbarrier_wait(bar.ptr_to([0]), txl.int32(0))'}
ALIAS = ('txl.ptx.st.shared.b16(s.ptr_to([tid]), word)\n'
         '        txl.ptx.mbarrier.arrive.shared.b64(bar.ptr_to([0]), txl.uint32(1))')

TILED = HEAD + '''    pool = txl.smem_pool()
    s = pool.alloc((64,), "uint16")
    word = txl.local_scalar("uint16")
    for k in range(2):
        txl.ptx.ld.global_.nc.b16(word, A.ptr_to([cta * 8, tid + 64 * k]))
        txl.ptx.st.shared.b16(s.ptr_to([tid]), word)
        BARRIER
        txl.ptx.ld.shared.b16(word, s.ptr_to([(tid + 1) % 64]))
        txl.ptx.st.global_.b16(C.ptr_to([cta * 8, tid + 64 * k]), word)
        txl.cuda.cta_sync()
'''


def fill(template, values):
    for name, value in values.items():
        template = template.replace(name, value)
    return template


def emit(name, **data):
    print('REVIEW ' + json.dumps({'probe': name, **data}, default=str), flush=True)


def usage(report):
    cov = (report.get('native') or {}).get('coverage') or {}
    return cov.get('resource_usage'), cov.get('resource_limits')


class Probe(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.path = Path(self.tmp.name) / 'kernel.py'

    def normalized(self, source):
        self.path.write_text(source)
        return normalize_for_checks(load_kernel(self.path))[0]

    def compare(self, name, source):
        """Gate (harness_check) vs full launch, per mode; plus the reduced report's usage."""
        import tirx_harness
        out = {}
        try:
            func = self.normalized(source)
        except Exception as e:
            emit(name, trace_error=repr(e)[:500])
            return None
        try:
            plan = analyze_ctas(func)
            out['plan'] = {k: plan[k] for k in ('classes', 'max_class', 'reps')}
        except CtaRefuse as e:
            out['refused'] = str(e)
        inputs = {str(p.name): np.zeros((128, 128), dtype='uint16') for p in func.params}
        for mode in ('synccheck', 'racecheck'):
            self.path.write_text(source)
            gate = check(self.path, mode)
            full = getattr(tirx_harness, mode)(func, dict(inputs)).to_dict()
            fk = diagnostic({'tool': mode, 'report': full})
            norm = gate['report'].get('analysis_normalization', {}) if isinstance(gate.get('report'), dict) else {}
            reduced = representative_check(mode, func, dict(inputs), {}) if 'plan' in out else None
            out[mode] = {
                'gate': {'status': gate.get('status'), 'failure_kind': gate.get('failure_kind'),
                         'verdict': (gate.get('report') or {}).get('verdict'), 'checked_ctas': norm.get('checked_ctas'),
                         'error': str(gate.get('error', ''))[:300]},
                'full': {'status': fk['status'], 'failure_kind': fk['failure_kind'], 'verdict': full.get('verdict'),
                         'kinds': sorted({str(f.get('kind')) for f in full.get('findings') or []}),
                         'n_findings': len(full.get('findings') or []),
                         'msg': [str(f.get('message'))[:200] for f in (full.get('findings') or [])[:2]],
                         'usage': usage(full)[0]},
                'reduced_usage': usage(reduced)[0] if reduced else None,
            }
        emit(name, **out)
        return out


class ReviewProbes(Probe):
    def test_float8_vector_view(self):
        for dt in ('float8_e4m3fnx4', 'float8_e5m2x4', 'float8_e4m3fnx2', 'float8_e8m0fnux4'):
            source = fill(F8VIEW, {'GRID': '16', 'DT': dt})
            self.compare('f8view-' + dt, source)

    def test_mbarrier_counters_and_schedules(self):
        cases = {
            'mbar_clean': {},
            'mbar_clean_long': {'WORK': '64'},
            'mbar_alias': {'SECOND': ALIAS},
            'mbar_nowait': {'WAIT': 'pass'},
            'mbar_alias_grid16': {'SECOND': ALIAS, 'GRID': '16'},
        }
        for name, change in cases.items():
            try:
                self.compare(name, fill(MBAR, {**MBAR_BASE, **change}))
            except Exception:
                emit(name, exception=traceback.format_exc()[-1500:])

    def test_tiled_counters(self):
        for name, change in {'tiled_clean': {'BARRIER': 'txl.cuda.cta_sync()'},
                             'tiled_race': {'BARRIER': 'pass'}}.items():
            self.compare(name, fill(TILED, {'GRID': '16', **change}))


if __name__ == '__main__':
    unittest.main()
