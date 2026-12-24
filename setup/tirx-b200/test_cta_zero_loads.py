"""Representative CTAs with addresses computed from read-only input memory, and typed views of global
tensors: python -m unittest test_cta_zero_loads.

Requires the native TIRx/NumSim runtime (the sandbox image), not CI. As in test_cta_classes, every
kernel's gate verdicts (harness_check, which may check one CTA per class) must equal the full
launch's, and each seeded bug must stay visible.
"""
from pathlib import Path
import tempfile
import unittest
from unittest import mock

import numpy as np

from factory_contract import load_kernel
from checker_compat import CtaRefuse, analyze_ctas, normalize_for_checks
from harness_check import check

# Each of 16 CTAs reads an index from B (never written), offsets its row of A and C by it, and copies
# the row through shared memory. The gate's inputs are zero, so the index is 0 in every CTA.
GATHER = '''import tirx_kernels.tirx_lite as txl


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
    idx = txl.local_scalar("uint16")
    LOADIDX
    PRELUDE
    for k in range(2):
        txl.ptx.ld.global_.nc.b16(word, A.ptr_to([ROW, tid + 64 * k]))
        txl.ptx.st.shared.b16(s.ptr_to([tid]), word)
        txl.cuda.cta_sync()
        txl.ptx.ld.shared.b16(word, s.ptr_to([(tid + 1) % 64]))
        txl.ptx.st.global_.b16(C.ptr_to([ROW, tid + 64 * k]), word)
        EXTRA
        txl.cuda.cta_sync()
'''
BASE = {'LOADIDX': 'txl.ptx.ld.global_.b16(idx, B.ptr_to([cta, 0]))',
        'ROW': 'cta * 8 + txl.cast(idx, "int64")', 'PRELUDE': 'pass', 'EXTRA': 'pass'}

# The rows of B are read at CTA-dependent positions that are not one translation of CTA 0's.
SCATTERED_READ = 'txl.ptx.ld.global_.b16(idx, B.ptr_to([(cta * cta) % 128, 8 * cta]))'

# A typed byte view of B: odd CTAs read a 2-byte word at an odd byte address (misaligned).
BYTE_VIEW = ('Bb = txl.decl_tensor((32768,), "uint8", data=txl.reinterpret(B.data, ty=txl.Ptr("uint8")))\n'
             '    txl.ptx.ld.global_.b16(idx, Bb.ptr_to([cta * 256 + OFFSET]))')


def gather(**changes):
    source = GATHER
    for name, value in {**BASE, **changes}.items():
        source = source.replace(name, value)
    return source


# (review probe F8RACE) A float8x4 view of C, 4-byte elements, and a plain bf16 store to C: thread 0
# of CTA c writes bytes [64c+4, 64c+8) through the view and [16c+4, 16c+6) directly, so CTAs 1 and 4
# both write bytes 68-69 (a cross-CTA race) while CTA 0 alone is clean.
F8RACE = '''import tirx_kernels.tirx_lite as txl


@txl.kernel()
def gemm(
    A: txl.Tensor((128, 128), "bfloat16"),
    B: txl.Tensor((128, 128), "bfloat16"),
    C: txl.Tensor((128, 128), "bfloat16"),
):
    txl.device_entry(launch=txl.cuda.LaunchConfig(grid=16, block=64))
    tid = txl.cast(txl.thread_id(), "int64")
    cta = txl.cast(txl.cta_id(), "int64")
    word = txl.local_scalar("uint32")
    half = txl.local_scalar("uint16")
    Cv = txl.decl_tensor((8192,), "DT", data=txl.reinterpret(C.data, ty=txl.Ptr("DT")))
    with txl.if_(tid == 0), txl.then_():
        txl.ptx.ld.global_.nc.b32(word, A.ptr_to([cta * 8, 0]))
        txl.ptx.ld.global_.nc.b16(half, A.ptr_to([cta * 8, 2]))
        txl.ptx.st.global_.b32(Cv.ptr_to([cta * 16 + 1]), word)
        txl.ptx.st.global_.b16(C.ptr_to([0, cta * 8 + 2]), half)
'''


class ZeroLoadTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.path = Path(self.tmp.name) / 'kernel.py'
        # On zeros alone: any other data in the index tensor sends most of these kernels out of bounds.
        zeros = mock.patch('harness_check.data_independent', lambda func, given: (True, None))
        zeros.start()
        self.addCleanup(zeros.stop)

    def normalized(self, source):
        self.path.write_text(source)
        return normalize_for_checks(load_kernel(self.path))[0]

    def full(self, func):
        import tirx_harness
        inputs = {str(p.name): np.zeros((128, 128), dtype='uint16') for p in func.params}
        return {mode: getattr(tirx_harness, mode)(func, inputs).to_dict()['verdict'] for mode in ('synccheck', 'racecheck')}

    def gate(self, source):
        self.path.write_text(source)
        out = {}
        for mode in ('synccheck', 'racecheck'):
            result = check(self.path, mode)
            norm = result['report'].get('analysis_normalization', {})
            out[mode] = (result['report']['verdict'], norm.get('checked_ctas'))
        return out

    def assert_parity(self, source):
        gate, full = self.gate(source), self.full(self.normalized(source))
        self.assertEqual({m: v for m, (v, _) in gate.items()}, full)
        return gate, full

    def test_index_read_from_unwritten_input_is_zero(self):
        plan = analyze_ctas(self.normalized(gather()))
        self.assertEqual((plan['classes'], plan['max_class']), (1, 16))
        gate, full = self.assert_parity(gather())
        self.assertEqual(full, {'synccheck': 'clean', 'racecheck': 'clean'})
        self.assertEqual(gate['racecheck'][1], 1)

    def test_reads_of_an_unwritten_input_need_not_be_one_translation(self):
        source = gather(LOADIDX=SCATTERED_READ)
        self.assertEqual(analyze_ctas(self.normalized(source))['classes'], 1)
        gate, full = self.assert_parity(source)
        self.assertEqual(full['racecheck'], 'clean')
        self.assertEqual(gate['racecheck'][1], 1)

    def test_typed_byte_view_of_a_global_tensor(self):
        source = gather(LOADIDX=BYTE_VIEW.replace('OFFSET', '0'))
        self.assertEqual(analyze_ctas(self.normalized(source))['classes'], 1)
        gate, _ = self.assert_parity(source)
        self.assertEqual(gate['racecheck'][1], 1)

    def test_seeded_bugs_are_refused_and_keep_their_full_verdict(self):
        cases = {
            # the zero index puts every CTA on rows 0-7 of C: a cross-CTA race
            'zero_index_collides': (gather(ROW='txl.cast(idx, "int64") * 8'), 'share written bytes', True),
            # the index is overwritten after the load: the last CTA's row is outside C
            'index_overwritten': (gather(PRELUDE='txl.ptx.mov.b16(idx, txl.uint16(8))'), 'may write', True),
            # odd CTAs read B misaligned (an engine fault the representative does not have)
            'misaligned_read': (gather(LOADIDX=BYTE_VIEW.replace('OFFSET', 'cta % 2')), 'alignment', True),
            # B is written by the kernel, so the index is not known to be zero
            'index_tensor_written': (gather(EXTRA='txl.ptx.st.global_.b16(B.ptr_to([cta, 1]), word)'), 'may write', False),
            # only some threads load the index; the others read it uninitialized
            'conditional_first_load': (gather(LOADIDX='with txl.if_(tid < 32), txl.then_():\n'
                                                      '        txl.ptx.ld.global_.b16(idx, B.ptr_to([cta, 0]))'),
                                       'may write', False),
        }
        for name, (source, reason, defect) in cases.items():
            with self.subTest(name):
                with self.assertRaises(CtaRefuse) as refused:
                    analyze_ctas(self.normalized(source))
                self.assertIn(reason, str(refused.exception))
                gate, full = self.assert_parity(source)
                self.assertEqual(gate['racecheck'][1], None)
                if defect:
                    self.assertNotEqual(full, {'synccheck': 'clean', 'racecheck': 'clean'})


    def test_vector_float8_view_is_refused_and_keeps_its_race(self):
        for dt in ('float8_e4m3fnx4', 'float8_e5m2x4'):
            with self.subTest(dt):
                source = F8RACE.replace('DT', dt)
                with self.assertRaises(CtaRefuse) as refused:
                    analyze_ctas(self.normalized(source))
                self.assertIn('vector dtype', str(refused.exception))
                gate, full = self.assert_parity(source)
                self.assertEqual(full['racecheck'], 'error')
                self.assertEqual(gate['racecheck'][1], None)

    def test_predicated_index_load_is_refused(self):
        # (review probe pred-0/pred-1) a preserve_dst load under a local predicate may not write the
        # index, so the index is not known to be zero; with p == 0 it is never loaded.
        for pval in ('0', '1'):
            with self.subTest(pred=pval):
                source = gather(LOADIDX=f'p = txl.local_scalar("int32", {pval})\n'
                                        '    txl.ptx.ld.global_.b16(idx, B.ptr_to([cta, 0]), pred=p, preserve_dst=True)')
                with self.assertRaises(CtaRefuse) as refused:
                    analyze_ctas(self.normalized(source))
                self.assertIn('may write', str(refused.exception))
                gate, _ = self.assert_parity(source)
                self.assertEqual(gate['racecheck'][1], None)

    def test_mbarrier_kernels_are_refused(self):
        source = gather(PRELUDE='bar = pool.alloc((1,), "uint64")\n'
                                '    with txl.if_(tid == 0), txl.then_():\n'
                                '        txl.ptx.mbarrier.init.shared.b64(bar.ptr_to([0]), txl.uint32(64))')
        with self.assertRaises(CtaRefuse) as refused:
            analyze_ctas(self.normalized(source))
        self.assertIn('mbarrier', str(refused.exception))


if __name__ == '__main__':
    unittest.main()
