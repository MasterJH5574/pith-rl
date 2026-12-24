"""Class terms by exact sums and representative-only addresses keep the proof: python -m unittest test_cta_shift.

Requires the native TIRx runtime, not CI (the end-to-end tests also NumSim, as test_cta_classes). `recheck`
is an independent, enumerating check of an accepted plan: it evaluates every collected value and every
global address of (a sample of) the CTAs at every thread and iteration and compares them with the
representative's. It is slow and complete where the analysis is fast and symbolic.
"""
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

import checker_compat as cc
from checker_compat import CtaRefuse, analyze_ctas, normalize_for_checks
from factory_contract import load_kernel

# A causal window of up to W keys over N positions, H heads: CTA c is one (position, head). The number of
# keys, the first key and the masks depend on the position; the shared addresses do not.
WINDOW = '''import tirx_kernels.tirx_lite as txl


@txl.kernel()
def gemm(
    A: txl.Tensor((64, 4, 16), "bfloat16"),
    B: txl.Tensor((64, 2, 16), "bfloat16"),
    C: txl.Tensor((64, 4, 16), "bfloat16"),
):
    txl.device_entry(launch=txl.cuda.LaunchConfig(grid=256, block=32))
    c = txl.cta_id()
    pos = c // 4
    h = c % 4
    g = h // 2
    t = txl.thread_id()
    pool = txl.smem_pool()
    ps = pool.alloc([32], "float32")
    nkeys = txl.min(txl.int32(8), pos + txl.int32(1))
    kbase = pos - nkeys + txl.int32(1)
    raw = txl.local_scalar("uint16")
    val = txl.local_scalar("float32")
    acc = txl.local_scalar("float32")
    txl.assign(acc, txl.float32(0.0))
    PRELUDE
    with txl.if_(FIRST), txl.then_():
        with txl.serial(16) as d:
            txl.ptx.ld.global_.b16(raw, B.ptr_to([kbase + t, g, d]))
            txl.ptx["cvt.f32.bf16"](val, raw)
            txl.ptx.add.f32(acc, acc, val)
    txl.ptx.st.shared.f32(ps.ptr_to([SLOT]), acc)
    BARRIER
    with txl.serial(8) as j:
        with txl.if_(SECOND), txl.then_():
            txl.ptx.ld.shared.f32(val, ps.ptr_to([j]))
            txl.ptx.add.f32(acc, acc, val)
    out = txl.local_scalar("uint16")
    txl.ptx["cvt.rn.bf16.f32"](out, acc)
    with txl.if_(t < 16), txl.then_():
        txl.ptx.st.global_.b16(C.ptr_to([ROW, h, t]), out)
    EXTRA
'''
# The same shape written as a script function: its assignments are lets, and it loads elements directly.
SCRIPT = '''from tvm_tirx.script import tirx as T


@T.function
def gemm(A: T.Tensor((64, 4, 16), "bfloat16"), B: T.Tensor((64, 2, 16), "bfloat16"), C: T.Tensor((64, 4, 16), "bfloat16")):
    with T.device_entry(launch=T.cuda.LaunchConfig(grid=256, block=16)):
        c = T.cuda.block_idx("x")
        t = T.cuda.linear_thread_id()
        pos = c // 4
        h = c % 4
        first = T.max(T.int32(0), pos - T.int32(7))
        key = first + t
        ps = T.alloc_shared((16,), "float32", align=16)
        acc = T.local_scalar("float32", init=0.0)
        out = T.local_scalar("bfloat16")
        if key <= pos:
            acc = acc + T.cast(A[pos, h, t], "float32") * T.cast(B[key, h // 2, t], "float32")
        ps[key - first] = acc
        T.cuda.cta_sync()
        acc = ps[(t + 1) % 16]
        EXTRA
        C[pos, h, t] = T.cast(acc, "bfloat16")
'''
DEFAULT = {'FIRST': 't < nkeys', 'SECOND': 'j < nkeys', 'SLOT': 't', 'BARRIER': 'txl.cuda.cta_sync()',
           'ROW': 'pos', 'PRELUDE': 'pass', 'EXTRA': 'pass'}


def window(**changes):
    source = WINDOW
    for name, value in {**DEFAULT, **changes}.items():
        source = source.replace(name, value)
    return source


def recheck(func, sample=512, seed=0):
    """analyze_ctas(func), its claims checked by enumeration; returns the plan."""
    seen = []
    collect = cc._Analysis.collect_key

    def recording(self, expr):
        seen.append((self, expr, [s for k, s, _ in self.loops if k == 'for'],
                     [g for k, g, _ in self.loops if k == 'if']))
        return collect(self, expr)
    with patch.object(cc._Analysis, 'collect_key', recording):
        plan = analyze_ctas(func)
    analysis, rep_of = seen[0][0] if seen else cc._Analysis(func).run(), plan['rep_of']
    ids = np.arange(analysis.ncta)
    if len(ids) > sample:
        ids = np.unique(np.r_[ids[:16], ids[-16:], np.random.default_rng(seed).choice(ids, sample, replace=False)])
    values = 0
    for _, expr, loops, guards in seen:
        for start in range(0, len(ids), 16):
            chunk = ids[start:start + 16]
            out = []
            for who in (chunk, rep_of[chunk]):
                try:
                    ev, valid = cc._site_points(analysis, {'loops': loops, 'guards': guards}, who)
                    out.append(None if ev is None else (np.broadcast_to(np.asarray(ev(expr)), valid.shape), valid))
                except (CtaRefuse, cc._TooLarge) as error:
                    out.append(type(error))
            if any(isinstance(x, type) for x in out):
                continue  # not computable without running the kernel (it reads memory, say)
            if out[0] is None or out[1] is None:
                assert out[0] is out[1], f'{expr}: only one of a CTA and its representative iterates'
                continue
            (mine, valid), (rep, rep_valid) = out
            assert np.array_equal(valid, rep_valid), f'{expr}: a CTA and its representative iterate differently'
            assert np.array_equal(mine[valid], rep[valid]), f'{expr} differs between a CTA and its representative'
            values += 1
    written, moved = analysis.written(), {}
    for site in analysis.sites:
        backing = cc._key(site['info']['backing'])
        for chunk, address, valid, rep in cc._site_chunks(analysis, site, ids, rep_of):
            delta = address - rep
            assert not np.any(valid & (delta % 16 != 0)), 'an access moves off its alignment'
            assert not valid.any() or (address[valid].min() >= 0 and address[valid].max() + site['width']
                                       <= analysis.backing_bytes[backing]), 'an access leaves its tensor'
            if backing in written:
                for cta, row, ok in zip(chunk, delta, valid):
                    for d in np.unique(row[ok]):
                        assert moved.setdefault((backing, int(cta)), int(d)) == d, 'not one translation'
    plan['rechecked_values'] = values
    return plan


class ShiftTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.path = Path(self.tmp.name) / 'kernel.py'

    def normalized(self, source):
        self.path.write_text(source)
        return normalize_for_checks(load_kernel(self.path))[0]

    def test_a_window_needs_one_cta_per_key_count(self):
        # 8 key counts; the position (64 values) and the head only move global addresses.
        for name, source in {
                'mask by the count': window(),
                'mask by the position': window(FIRST='kbase + t <= pos', SECOND='kbase + j <= pos'),
                'shared slot by the position': window(SLOT='kbase + t - kbase'),
                'direct loads and lets': SCRIPT.replace('EXTRA', 'pass'),
                'first key by a select': window(PRELUDE='kbase = txl.Select(pos < 7, txl.int32(0), pos - 7)'),
        }.items():
            with self.subTest(name):
                plan = recheck(self.normalized(source))
                self.assertEqual((plan['classes'], plan['max_class']), (8, 57 * 4))
                self.assertGreater(plan['rechecked_values'], 0)

    def test_large_classes_are_split_evenly(self):
        rng = np.random.default_rng(0)
        for _ in range(300):
            ncta = int(rng.integers(2, 5000))
            key = np.minimum(rng.integers(0, max(1, int(rng.integers(1, 40))), ncta), rng.integers(0, 40))
            _, first, inverse = np.unique(key, return_index=True, return_inverse=True)
            f, i = cc._split_classes(first, inverse)
            self.assertTrue(np.array_equal(key[f[i]], key))            # a representative of the CTA's class
            self.assertTrue(np.array_equal(i[f], np.arange(len(f))))   # which represents itself
            if ncta > cc.SPLIT_CTAS or len(first) * np.bincount(inverse).max() <= cc.SPLIT_CTAS:
                self.assertEqual(len(f), len(first))
            elif len(f) != len(first):
                self.assertLessEqual(len(f), min(5 * len(first) + 1, ncta // 2))
        # 16 classes of 2 CTAs and one of 992 (gqa_window_attention 803e27): bound 17 x 992 = 16,864.
        key = np.r_[np.repeat(np.arange(16), 2), np.full(992, 16)]
        _, first, inverse = np.unique(key, return_index=True, return_inverse=True)
        f, i = cc._split_classes(first, inverse)
        self.assertLess(len(f) * np.bincount(i).max(), 3750)

    def test_what_still_makes_or_splits_a_class(self):
        cases = {
            # the head picks a shared slot: 8 key counts x 4 heads
            'head in a shared address': (window(SLOT='(t + h) % 32'), 32),
            # the position itself decides a branch, stored or multiplied by a thread value: every position
            'position stored': (window(PRELUDE='x = txl.local_scalar("int32", pos)'), 64),
            'position times thread': (window(EXTRA='with txl.if_(t * pos == txl.int32(5)), txl.then_():\n'
                                                   '        txl.cuda.warp_sync()'), 64),
            'position under a modulo': (window(EXTRA='with txl.if_((t + pos) % 3 == txl.int32(5)), txl.then_():\n'
                                                     '        txl.cuda.warp_sync()'), 64),
        }
        for name, (source, classes) in cases.items():
            with self.subTest(name):
                self.assertEqual(recheck(self.normalized(source))['classes'], classes)

    def test_a_lazy_operand_reads_memory_by_its_condition(self):
        # Found by the 2026-12-22 review: the value is never used, but only position 37 loads ps, and
        # that load races. Its condition must split the class whatever happens to the value.
        load = 'ps[(t + 1) % 16]'
        cases = {
            'select': f'x = T.Select(pos == 37, {load}, T.float32(0.0))',
            'if_then_else': f'x = T.if_then_else(pos == 37, {load}, T.float32(0.0))',
            'logical_and': f'x = T.logical_and(pos == 37, {load} > T.float32(0.0))',
            'logical_or': f'x = T.logical_or(pos != 37, {load} > T.float32(0.0))',
            'chain': f'x = T.Select(pos == 37, {load}, T.float32(0.0))\n        y = x + T.float32(1.0)',
            'evaluate': f'T.evaluate(T.if_then_else(pos == 37, {load}, T.float32(0.0)))',
        }
        clean = analyze_ctas(self.normalized(SCRIPT.replace('EXTRA', 'pass')))
        for name, line in cases.items():
            with self.subTest(name):
                # before the barrier, where it races with ps[key - first] = acc
                source = SCRIPT.replace('EXTRA', 'pass').replace('        T.cuda.cta_sync()',
                                                                 f'        {line}\n        T.cuda.cta_sync()', 1)
                plan = analyze_ctas(self.normalized(source))
                self.assertEqual(plan['classes'], clean['classes'] + 1)
                pos = np.arange(256) // 4
                self.assertEqual({int(p) for p in pos[np.isin(plan['rep_of'], plan['rep_of'][pos == 37])]}, {37})

    def test_a_byte_offset_address_is_not_a_class_term(self):
        plain = "x = T.local_scalar('uint16', init=0)\n        T.ptx.%s"
        offset = 'T.ptr_byte_offset(%s.data, pos * 128 + h * 32 + t * 2, ty=%s.data.ty)'
        for name, op in {'load': 'ld.global_.b16(x, %s)' % (offset % ('A', 'A')),
                         'store': 'st.global_.b16(%s, x)' % (offset % ('C', 'C'))}.items():
            with self.subTest(name):
                self.assertEqual(recheck(self.normalized(SCRIPT.replace('EXTRA', plain % op)))['classes'], 8)

    def test_a_division_that_can_fail_splits_wherever_it_is(self):
        for name, line in {'evaluate': 'T.evaluate(100 // (pos + t - 200))', 'let': 'z = 100 // (pos + t - 200)',
                           'pure operand': 'T.evaluate(T.if_then_else(t < 4, 100 // (pos + t - 200), 3))'}.items():
            with self.subTest(name):
                self.assertEqual(analyze_ctas(self.normalized(SCRIPT.replace('EXTRA', line)))['classes'], 64)

    def test_a_local_element_is_the_same_element(self):
        cases = {
            'an index that memory changes': (
                'l = T.alloc_local((2,), "int32")\n        j = T.local_scalar("int32", init=0)\n'
                '        l[j] = 1\n        j = 1 - j\n        C[pos + 1 - l[j], h, t] = T.bfloat16(0.0)', 'indexed by memory'),
            'a zero read outside its array': (
                'z = T.alloc_local((1,), "int32")\n        z[0] = 0\n'
                '        C[pos + z[h], h, t] = T.bfloat16(0.0)', 'another element'),
        }
        for name, (lines, reason) in cases.items():
            with self.subTest(name), self.assertRaises(CtaRefuse) as refused:
                analyze_ctas(self.normalized(SCRIPT.replace('EXTRA', lines)))
            self.assertIn(reason, str(refused.exception))

    def test_a_chain_of_sums_is_linear(self):
        chain = '\n        '.join(f'v{i + 1} = (v{i} + v{i}) % 64 + v{i} - v{i}' for i in range(40))
        import time
        start = time.monotonic()
        try:
            analyze_ctas(self.normalized(SCRIPT.replace('EXTRA', f'v0 = pos + t\n        {chain}')))
        except CtaRefuse:
            pass
        self.assertLess(time.monotonic() - start, 20)

    def test_a_shared_operand_is_visited_once(self):
        # A running maximum written with Select names its value twice per step: 2 ** 14 paths. (The
        # loader walks every path too, so more steps would only time it.)
        steps = """m = val + acc
    for i in range(14):
        q = acc + txl.float32(float(i))
        m = txl.Select(m < q, q, m)
    txl.assign(acc, m)"""
        func, visits, lazy = self.normalized(window(EXTRA=steps)), [], cc._Analysis.lazy_condition
        with patch.object(cc._Analysis, 'lazy_condition', lambda *a: (visits.append(1), lazy(*a))[1]):
            self.assertEqual(analyze_ctas(func)['classes'], 8)
        self.assertLess(len(visits), 500)

    def test_a_wrapping_sum_is_not_a_sum(self):
        # uint8: t + 4 * pos wraps from position 57 on, so its comparison does not depend on
        # B = 4 * pos - 250 alone; the operands are class terms, and evaluating them is what is left.
        wrap = window(PRELUDE='u = txl.cast(t, "uint8") + txl.cast(pos * 4, "uint8")',
                      EXTRA='with txl.if_(u < txl.cast(pos * 4, "uint8")), txl.then_():\n        txl.cuda.warp_sync()')
        self.assertEqual(recheck(self.normalized(wrap))['classes'], 64)

    def test_refusals(self):
        cases = {
            'two positions write a row': (window(ROW='pos // 2'), 'share written bytes'),
            'last position writes outside': (window(ROW='pos + pos // 63'), 'outside'),
            'first positions read before the tensor': (window(FIRST='t < 8', PRELUDE='kbase = pos - 7'), 'outside'),
            'one key too many': (window(FIRST='t <= nkeys'), 'outside'),
            'a global element as a destination': (
                SCRIPT.replace('EXTRA', 'T.ptx.mov.b16(C[pos, h, t], out)'), 'global element'),
            'a divisor from the CTA index': (
                SCRIPT.replace('EXTRA', 'z = 100 // (pos - 40)'), 'division by zero'),
        }
        for name, (source, reason) in cases.items():
            with self.subTest(name):
                with self.assertRaises(CtaRefuse) as refused:
                    analyze_ctas(self.normalized(source))
                self.assertIn(reason, str(refused.exception))

    def test_a_variable_bound_twice_is_refused(self):
        import tvm_tirx as tvm
        func = self.normalized(window())
        analysis = cc._Analysis(func)
        var = tvm.tirx.Var('v', 'int32')
        analysis.bind(var, tvm.tirx.const(1, 'int32'))
        with self.assertRaises(CtaRefuse):
            analysis.bind(var, tvm.tirx.const(2, 'int32'))

    def test_representative_points_decide_like_every_ctas_points(self):
        # The enumeration of every CTA (sites that are not sums) and of the representatives agree.
        class NoShift:
            def __init__(self, *_):
                raise cc._NotAffine()
        sources = [window(), window(ROW='pos // 2'), window(ROW='pos + pos // 63'), window(FIRST='t <= nkeys'),
                   window(FIRST='kbase + t <= pos'), window(ROW='(pos * 5) % 64'), window(ROW='63 - pos')]
        for source in sources:
            func, out = self.normalized(source), []
            for shift in (cc._Shift, NoShift):
                with patch.object(cc, '_Shift', shift):
                    try:
                        out.append(analyze_ctas(func)['reps'])
                    except CtaRefuse as error:
                        # The first of the two reasons: the second is of _by_dimension, which needs _Shift.
                        out.append(str(error).split('; ')[0].split(' in [')[0].split(' outside')[0])
            self.assertEqual(*out)

    def test_seeded_bugs_keep_their_full_launch_verdict(self):
        from harness_check import check, diagnostic
        from test_cta_classes import full_report
        shapes = {'A': (64, 4, 16), 'B': (64, 2, 16), 'C': (64, 4, 16)}
        cases = {
            'clean': (window(), 8),
            'shared race': (window(BARRIER='pass'), 8),
            'shared race at one key count': (
                window(BARRIER='with txl.if_(nkeys != 5), txl.then_():\n        txl.cuda.cta_sync()'), 8),
            'shared race at one position': (
                window(BARRIER='with txl.if_(pos != 37), txl.then_():\n        txl.cuda.cta_sync()'), 9),
            'two positions write a row': (window(ROW='pos // 2'), None),
        }
        for name, (source, checked) in cases.items():
            # Its buffers are not the task's: check_declared, which refuses them, is off here.
            with self.subTest(name), patch('harness_check.static_shape', lambda p, *_: shapes[str(p.name)]), \
                    patch('harness_check.check_declared', lambda *_: None):
                func = self.normalized(source)
                inputs = {n: np.zeros(s, dtype='uint16') for n, s in shapes.items()}
                for mode in ('racecheck', 'synccheck'):
                    gate = check(self.path, mode)
                    full = full_report(mode, func, inputs)
                    self.assertEqual(gate['report']['verdict'], full['verdict'], mode)
                    self.assertEqual(gate['failure_kind'], diagnostic({'tool': mode, 'report': full})['failure_kind'])
                    if mode == 'racecheck':
                        self.assertEqual(gate['report']['analysis_normalization'].get('checked_ctas'), checked)
                        self.assertEqual(full['verdict'] == 'clean', name == 'clean')

    def test_large_launch_keeps_its_sampled_synccheck(self):
        # 5,000 CTAs: the full search is estimated past its 30 s limit, that of the representatives is not.
        import tirx_harness
        shapes = {'A': (1250, 4, 16), 'B': (1250, 2, 16), 'C': (1250, 4, 16)}
        inputs = {n: np.zeros(s, dtype='uint16') for n, s in shapes.items()}

        def large(**changes):
            source = window(**changes).replace('(64, 4, 16)', '(1250, 4, 16)').replace('(64, 2, 16)', '(1250, 2, 16)')
            return self.normalized(source.replace('grid=256', 'grid=5000'))
        func, info = large(), {}
        report = cc.representative_check('synccheck', func, inputs, info)
        self.assertFalse(cc._within_limits(report, analyze_ctas(func)['max_class']))
        self.assertEqual((report['verdict'], info['launched_ctas']), ('clean', 5000))
        self.assertLess(info['checked_ctas'], 5000)
        self.assertEqual(tirx_harness.synccheck(func, inputs).to_dict()['verdict'], 'clean')
        # A barrier that some warps of one position skip is still found, by the full launch.
        broken = large(BARRIER='with txl.if_((pos != 1247) | (t < 16)), txl.then_():\n        txl.cuda.cta_sync()')
        self.assertIsNone(cc.representative_check('synccheck', broken, inputs, {}))
        self.assertEqual(tirx_harness.synccheck(broken, inputs).to_dict()['verdict'], 'error')

    def test_a_named_barrier_must_count_the_whole_cta(self):
        for name, count, sampled in (('literal', 'txl.uint32(32)', True), ('cast', 'txl.cast(16 + 16, "uint32")', True),
                                     ('half', 'txl.uint32(16)', False), ('more', 'txl.uint32(64)', False),
                                     ('by the position',
                                      'txl.Select(pos == 37, txl.uint32(16), txl.uint32(32))', False),
                                     ('by the thread', 'txl.cast(32 - t, "uint32")', False),
                                     ('from memory', 'txl.cast(raw, "uint32")', False)):
            func = self.normalized(window(BARRIER=f'txl.ptx.bar.sync(txl.uint32(0), {count})'))
            with self.subTest(name):
                if sampled:
                    self.assertEqual(analyze_ctas(func)['classes'], 8)
                else:
                    with self.assertRaisesRegex(CtaRefuse, 'named barrier'):
                        analyze_ctas(func)

    def test_a_count_changed_after_its_barrier_is_refused(self):
        for name, prelude, barrier in (
                ('assigned again', 'n = txl.local_scalar("uint32")\n    txl.assign(n, txl.uint32(32))',
                 'txl.ptx.bar.sync(txl.uint32(0), n)\n    txl.assign(n, txl.uint32(16))'),
                ('moved into', 'n = txl.local_scalar("uint32")\n    txl.assign(n, txl.uint32(32))',
                 'txl.ptx.bar.sync(txl.uint32(0), n)\n    txl.ptx.mov.u32(n, txl.uint32(16))'),
                ('assigned in a branch', 'n = txl.local_scalar("uint32")\n'
                 '    with txl.if_(t < 16), txl.then_():\n        txl.assign(n, txl.uint32(32))',
                 'txl.ptx.bar.sync(txl.uint32(0), n)')):
            with self.subTest(name), self.assertRaisesRegex(CtaRefuse, 'local|named barrier'):
                analyze_ctas(self.normalized(window(PRELUDE=prelude, BARRIER=barrier)))

    def test_ordered_loads_and_stores_are_refused(self):
        for access in ('ld.volatile.shared.f32', 'ld.relaxed.cta.shared.f32', 'ld.acquire.cta.shared.f32'):
            source = window().replace('txl.ptx.ld.shared.f32(', f'txl.ptx["{access}"](')
            with self.subTest(access), self.assertRaisesRegex(CtaRefuse, 'ordered access'):
                analyze_ctas(self.normalized(source))
        for access in ('st.volatile.shared.f32', 'st.relaxed.cta.shared.f32', 'st.release.cta.shared.f32'):
            source = window().replace('txl.ptx.st.shared.f32(', f'txl.ptx["{access}"](')
            with self.subTest(access), self.assertRaisesRegex(CtaRefuse, 'ordered access'):
                analyze_ctas(self.normalized(source))


if __name__ == '__main__':
    unittest.main()
