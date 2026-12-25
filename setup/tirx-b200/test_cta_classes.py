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
import harness_check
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
    PRELUDE
    for k in range(2):
        txl.ptx.ld.global_.nc.b16(word, A.ptr_to([FROM, tid + 64 * k]))
        txl.ptx.st.shared.b16(s.ptr_to([tid]), word)
        BARRIER
        txl.ptx.ld.shared.b16(word, s.ptr_to([(tid + 1) % 64]))
        txl.ptx.st.global_.b16(C.ptr_to([ROW, tid + 64 * k]), word)
        EXTRA
        txl.cuda.cta_sync()
'''
# A column-major view of C: its addresses are not the row-major flattening of its indices.
LAYOUT = '''from tvm_tirx.script import tirx as T
@T.function
def gemm(A: T.Tensor((128, 128), "bfloat16"), B: T.Tensor((128, 128), "bfloat16"), C: T.Tensor((128, 128), "bfloat16")):
    T.device_entry(launch=T.cuda.LaunchConfig(grid=16, block=64))
    b = T.cuda.block_idx("x")
    t = T.cuda.thread_idx("x")
    Ct = T.decl_tensor(C.data, ty_args=[T.Tensor((128, 128), T.bfloat16, layout=T.TileLayout.from_iters(shard=[T.Iter(128, 1, "m"), T.Iter(128, 128, "m")], replica=[]))])
    Ct[b * 8, t] = A[b * 8, t]
'''
# 4096 blocks that pass each word through a local array with st.local and ld.local.
LOCAL_ACCESS = '''import tirx_kernels.tirx_lite as txl


@txl.kernel()
def gemm(
    A: txl.Tensor((4096, 64), "bfloat16"),
    B: txl.Tensor((4096, 64), "bfloat16"),
    C: txl.Tensor((4096, 64), "bfloat16"),
):
    txl.device_entry(launch=txl.cuda.LaunchConfig(grid=4096, block=64))
    tid = txl.thread_id()
    cta = txl.cta_id()
    array = txl.alloc_local((8,), "uint16")
    word = txl.local_scalar("uint16")
    txl.ptx.ld.global_.b16(word, A.ptr_to([cta, tid]))
    txl.ptx.st.local_.b16(array.ptr_to([INDEX]), word)
    txl.ptx.ld.local_.b16(word, array.ptr_to([INDEX]))
    txl.ptx.st.global_.b16(C.ptr_to([cta, tid]), word)
'''
CLEAN = {'FROM': 'ROW', 'ROW': 'cta * 8', 'BARRIER': 'txl.cuda.cta_sync()', 'PRELUDE': 'pass', 'EXTRA': 'pass'}

def kernel(**changes):
    source = TILED
    for name, value in {**CLEAN, **changes}.items():
        source = source.replace(name, value)
    return source


# A local array stored in one loop and read in a nested one: tirx-lite names both loop variables
# alike, so loc[j] prints as loc[i]. CTA c writes rows c and c + 1.
SHADOW = '''import tirx_kernels.tirx_lite as txl


@txl.kernel()
def gemm(
    A: txl.Tensor((128, 128), "bfloat16"),
    B: txl.Tensor((128, 128), "bfloat16"),
    C: txl.Tensor((128, 128), "bfloat16"),
):
    txl.device_entry(launch=txl.cuda.LaunchConfig(grid=16, block=64))
    tid = txl.cast(txl.thread_id(), "int64")
    cta = txl.cast(txl.cta_id(), "int64")
    word = txl.local_scalar("uint16")
    loc = txl.alloc_local([2], "int64")
    txl.ptx.ld.global_.nc.b16(word, A.ptr_to([cta, tid]))
    with txl.serial(2) as i:
        o = i
        txl.assign(loc[i], txl.cast(i, "int64") * 64)
        with txl.serial(o + 1) as j:
            txl.ptx.st.global_.b16(C.ptr_to([cta + 1 + loc[j] // 64 - txl.cast(o, "int64"), tid]), word)
'''


# Each of 16 CTAs copies 8 rows through two shared-memory slots: warp 0 fills them with cp.async and arrives on
# `full`, warp 1 stores them and arrives on `empty`. TMEM adds one tensor-memory allocation of the CTA.
PIPE = '''import tirx_kernels.tirx_lite as txl


@txl.kernel()
def gemm(
    A: txl.Tensor((128, 128), "bfloat16"),
    B: txl.Tensor((128, 128), "bfloat16"),
    C: txl.Tensor((128, 128), "bfloat16"),
):
    txl.device_entry(launch=txl.cuda.LaunchConfig(grid=16, block=96))
    tid, warp, lane = txl.thread_id(), txl.warp_id(), txl.lane_id()
    cta = txl.cast(txl.cta_id(), "int64")
    pool = txl.smem_pool()
    buf = pool.alloc((2, 256), "uint16", align=128)
    full = pool.alloc((2,), "uint64", align=8)
    empty = pool.alloc((2,), "uint64", align=8)
    slot = pool.alloc((2,), "uint32", align=4)
    state = txl.local_scalar("uint64")
    word = txl.local_scalar("uint16")
    tmem = txl.local_scalar("uint32")
    with txl.if_(tid == 0), txl.then_():
        for s in range(2):
            txl.ptx.mbarrier.init.shared.b64(full.ptr_to([s]), txl.uint32(COUNT))
            txl.ptx.mbarrier.init.shared.b64(empty.ptr_to([s]), txl.uint32(32))
        txl.ptx.fence.mbarrier_init.release.cluster()
    INIT
    TMEM
    with txl.if_(warp == 0), txl.then_():
        for i in range(4):
            if i >= 2:
                WAIT_EMPTY
            txl.ptx["cp.async.cg.shared.global"](
                buf.ptr_to([i % 2, 8 * lane]), A.ptr_to([ROW + 2 * i + lane // 16, 8 * (lane % 16)]), 16, 16)
            txl.ptx["cp.async.mbarrier.arrive.noinc.shared.b64"](full.ptr_to([i % 2]))
    with txl.if_(warp == 1), txl.then_():
        for i in range(4):
            WAIT_FULL
            for r in range(8):
                txl.ptx.ld.shared.b16(word, buf.ptr_to([i % 2, 32 * r + lane]))
                txl.ptx.st.global_.b16(C.ptr_to([OUT + 2 * i + r // 4, 32 * (r % 4) + lane]), word)
            txl.ptx.mbarrier.arrive.shared.b64(state, empty.ptr_to([i % 2]), txl.uint32(1))
    EXTRA
'''
PIPE_CLEAN = {'COUNT': '32', 'INIT': 'txl.ptx.bar.sync(txl.uint32(0), txl.uint32(96))', 'TMEM': 'pass',
              'WAIT_EMPTY': 'txl.cuda.mbarrier_wait(empty.ptr_to([i % 2]), i // 2 - 1)', 'ROW': 'cta * 8', 'OUT': 'cta * 8',
              'WAIT_FULL': 'txl.cuda.mbarrier_wait(full.ptr_to([i % 2]), i // 2)', 'EXTRA': 'pass'}
_ALLOC = """with txl.if_(warp == {warp}), txl.then_():
        txl.ptx["tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32"](txl.address_of(slot[{slot}]), txl.uint32(64))
    """
_USE = """txl.ptx.bar.sync(txl.uint32(0), txl.uint32(96))
    txl.ptx.ld.shared.u32(tmem, slot.ptr_to([0]))
    """
_FREE = """txl.ptx.bar.sync(txl.uint32(0), txl.uint32(96))
    with txl.if_(warp == 0), txl.then_():
        txl.ptx["tcgen05.dealloc.cta_group::1.sync.aligned.b32"](tmem, txl.uint32(64))"""
TMEM = {'TMEM': _ALLOC.format(warp=0, slot=0) + _USE, 'EXTRA': _FREE}


# {name: changes}: a kernel with an mbarrier or tensor memory is never reduced, whether it is right or wrong. What the
# checks find in it can depend on when its copies land, which follows the steps of the whole launch.
PIPES = {
    'correct': {},
    'correct with tensor memory': TMEM,
    'the wrong phase': {'WAIT_FULL': PIPE_CLEAN['WAIT_FULL'].replace('i // 2)', '(i // 2) ^ 1)')},
}


def pipe(**changes):
    source = PIPE
    for name, value in {**PIPE_CLEAN, **changes}.items():
        source = source.replace(name, value)
    return source


# Four sequences share 64 rows (CU holds where each starts); a tile is up to 8 rows of one sequence, and each of the
# 8 heads of a tile has a CTA of its own. A CTA finds its rows from CU. 12 tiles always suffice: the last may be empty.
VARLEN = '''import tirx_kernels.tirx_lite as txl
from tvm_tirx.script import tirx as T


@txl.kernel()
def varlen(Q: txl.Tensor((64, 8, 32), "bfloat16"), CU: txl.Tensor((5,), "int32"), O: txl.Tensor((64, 8, 32), "bfloat16")):
    txl.device_entry(launch=txl.cuda.LaunchConfig(grid=96, block=64))
    tid, warp, lane = txl.thread_id(), txl.warp_id(), txl.lane_id()
    cta = txl.cta_id()
    tile, head = (cta // 8).astype("int32"), (cta % 8).astype("int32")
    pool = txl.smem_pool()
    s = pool.alloc((8, 32), "uint16", align=128)
    word = txl.local_scalar("uint16")

    def at(index):
        value = txl.local_scalar("int32")
        txl.ptx.ld.global_.b32(value, CU.ptr_to([index]))
        return value

    seq, part, seen = (txl.local_scalar("int32", v) for v in (-1, 0, 0))
    for n in range(4):
        tiles = (at(n + 1) - at(n) + 7) // 8
        with txl.if_((seq < 0) & (tile < seen + tiles)), txl.then_():
            txl.assign(seq, n)
            txl.assign(part, tile - seen)
        txl.assign(seen, seen + tiles)
    with txl.if_(FOUND), txl.then_():
        first = txl.local_scalar("int32", at(seq) + part * 8)
        rows = txl.local_scalar("int32", T.min(8, at(seq + 1) - first))
        with txl.serial(rows) as i:
            with txl.if_(warp == i % 2), txl.then_():
                txl.ptx.ld.global_.b16(word, SOURCE)
                txl.ptx.st.shared.b16(s.ptr_to([i, lane]), word)
        BARRIER
        with txl.serial(COUNT) as i:
            with txl.if_(warp == (i + 1) % 2), txl.then_():
                txl.ptx.ld.shared.b16(word, s.ptr_to([i, lane]))
                txl.ptx.st.global_.b16(O.ptr_to([txl.cast(first + i, "int64"), HEAD, lane]), word)
'''
VARLEN_CLEAN = {'FOUND': 'seq >= 0', 'SOURCE': 'Q.ptr_to([txl.cast(first + i, "int64"), head, lane])',
                'BARRIER': 'txl.cuda.cta_sync()', 'COUNT': 'rows', 'HEAD': 'head'}
_SKIPPED = 'with txl.if_({}), txl.then_():\n            txl.cuda.cta_sync()'
_LENGTHS = (17, 1, 0, 46)
# {name: (changes, CTAs checked or None for the full launch)}
VARLENS = {
    'correct': ({}, 12),
    'no barrier for a sequence of one row': ({'BARRIER': _SKIPPED.format('rows > 1')}, 12),
    'no barrier in the last tile of a sequence': ({'BARRIER': _SKIPPED.format('rows == 8')}, 12),
    'no barrier in the first tile': ({'BARRIER': _SKIPPED.format('tile != 0')}, 12),
    'no barrier for one head': ({'BARRIER': _SKIPPED.format('head != 5')}, 24),
    'the tile past the last sequence writes too': ({'FOUND': 'seq >= -1', 'COUNT': '8'}, 12),
    'a tile writes a row of the next': ({'COUNT': 'T.min(rows + 1, 8)'}, 12),
    'two heads write one': ({'HEAD': 'head // 2'}, None),
    'a head reads what another writes': (
        {'SOURCE': 'O.ptr_to([txl.cast(first + i, "int64"), (head + 1) % 8, lane])'}, None),
    'a head of the last index': ({'HEAD': 'head + 1'}, None),
}


def varlen(**changes):
    source = VARLEN
    for name, value in {**VARLEN_CLEAN, **changes}.items():
        source = source.replace(name, value)
    return source


_ROW = 'row = txl.local_scalar("int64", cta * 8)'
_SKIP = 'with txl.if_({}), txl.then_():\n            txl.cuda.cta_sync()'
# A local that names a value of the CTA index and only picks global rows: every CTA is in one class.
PLAIN = {
    'a row': {'PRELUDE': _ROW, 'ROW': 'row'},
    'a row from another local': {'PRELUDE': 'part = txl.local_scalar("int64", cta * 4)\n    '
                                            'row = txl.local_scalar("int64", part * 2)', 'ROW': 'row'},
    'a row with a thread term': {'PRELUDE': 'row = txl.local_scalar("int64", cta * 8 + tid // 32)', 'ROW': 'row'},
    'a local nothing reads': {'PRELUDE': 'row = txl.local_scalar("int64", cta)'},
}
# {name: (changes, classes or None for a refusal)}: the same local, where it is no plain name of its value or
# where its value steers more than a global address.
NOT_PLAIN = {
    'handed to an operation': ({'PRELUDE': _ROW + '\n    txl.ptx.mov.b64(row, row)', 'ROW': 'row'}, None),
    'assigned twice': ({'PRELUDE': _ROW + '\n    txl.assign(row, cta * 8)', 'ROW': 'row'}, None),
    'assigned under a branch': ({'PRELUDE': 'row = txl.local_scalar("int64")\n    with txl.if_(tid < 64), txl.then_():\n'
                                            '        txl.assign(row, cta * 8)', 'ROW': 'row'}, None),
    # Every CTA but the last meets at the barrier; the last one races.
    'the condition of a barrier': ({'PRELUDE': _ROW, 'ROW': 'row', 'BARRIER': _SKIP.format('row != 120')}, 2),
    'the condition of a barrier through a let': (
        {'PRELUDE': _ROW + '\n    last = row != 120', 'ROW': 'row', 'BARRIER': _SKIP.format('last')}, 2),
    'a shared address': ({'PRELUDE': 'side = txl.local_scalar("int64", cta % 2)',
                          'EXTRA': 'txl.ptx.ld.shared.b16(word, s.ptr_to([(tid + side) % 64]))'}, 2),
    'a stored value': ({'PRELUDE': 'mark = txl.local_scalar("int64", cta)',
                        'EXTRA': 'txl.cuda.cta_sync()\n        '
                                 'txl.ptx.st.shared.b16(s.ptr_to([tid]), txl.cast(mark, "uint16"))'}, None),
    'a loop bound': ({'PRELUDE': 'side = txl.local_scalar("int64", cta % 2)',
                      'EXTRA': 'with txl.serial(txl.cast(side, "int32") + 1) as i:\n            txl.cuda.cta_sync()'}, 2),
    # Two such locals print alike; each is its own class term.
    'two locals that print alike': (
        {'PRELUDE': 'a = txl.local_scalar("int64", cta % 2)\n    a = [a, txl.local_scalar("int64", cta // 2 % 2)]',
         'EXTRA': 'txl.cuda.cta_sync()\n        '
                  'txl.ptx.st.shared.b16(s.ptr_to([tid]), txl.cast(a[0], "uint16"))\n        '
                  'txl.ptx.st.shared.b16(s.ptr_to([tid]), txl.cast(a[1], "uint16"))'}, 4),
}


# Kernels whose reduced launch would have been clean although the full launch is not, had the
# analysis missed what they do (the 2026-12-12 review): each must be refused, and keep its verdict.
_C = 'txl.cast((txl.cast(txl.thread_id(), "int32") ^ txl.int32(5)) >= txl.int32(0), "int32")'
UNSEEN = {
    # the CTA index read through a special register: only CTA 5 skips the barrier (a race)
    'ctaid_special_register': (kernel(BARRIER='with txl.if_(txl.cuda.mov_sreg(32, "ctaid.x") != 5), txl.then_():\n'
                                              '            txl.cuda.cta_sync()'), 'operation'),
    # a uint32 guard that wraps for threads 0-31: every CTA also writes row 0 of C. The guard cannot
    # be evaluated exactly, so it is not used to drop the store; the store itself then refuses.
    'wrapping_guard': (kernel(EXTRA='with txl.if_(txl.cast(txl.thread_id(), "uint32") - txl.uint32(32) '
                                    '>= txl.uint32(1024)), txl.then_():\n'
                                    '            txl.ptx.st.global_.b16(C.ptr_to([0, tid]), word)'), 'C:'),
    # an int8 cast that wraps: CTAs 0 and 8 write the same rows
    'wrapping_address': (kernel(FROM='cta * 8', ROW='txl.cast(txl.cast(cta * 16, "int8"), "int64") % 128'), 'range'),
    # an int32 shift by 33 is a shift by 1 in the checker (the amount wraps): the guard is true for
    # threads 2-63, so every CTA also writes row 0 of C
    'wide_shift_guard': (kernel(EXTRA='with txl.if_((txl.cast(txl.thread_id(), "int32") >> (txl.cast(cta, "int32") // txl.int32(64) + txl.int32(33))) '
                                      '> txl.int32(0)), '
                                      'txl.then_():\n'
                                      '            txl.ptx.st.global_.b16(C.ptr_to([0, tid]), word)'), 'C:'),
    # a cast to bool is a test against zero: the guard is true for every thread, so every CTA also
    # writes row 0 of C
    'bool_cast_guard': (kernel(EXTRA='with txl.if_(txl.cast(txl.cast(txl.cast(txl.thread_id(), "int32") + txl.int32(2), '
                                     '"bool"), "int32") == txl.int32(1)), txl.then_():\n'
                                     '            txl.ptx.st.global_.b16(C.ptr_to([0, tid]), word)'), 'C:'),
    # an int32 made from a comparison is 1, so c + c is 2 and ~c is -2 (not numpy's logical bool
    # arithmetic): both guards are true for every thread, so every CTA also writes row 0 of C
    'bool_as_int_sum': (kernel(EXTRA=f'with txl.if_({_C} + {_C} == txl.int32(2)), txl.then_():\n'
                                     '            txl.ptx.st.global_.b16(C.ptr_to([0, tid]), word)'), 'C:'),
    'bool_as_int_not': (kernel(EXTRA=f'with txl.if_(~{_C} == txl.int32(-2)), txl.then_():\n'
                                     '            txl.ptx.st.global_.b16(C.ptr_to([0, tid]), word)'), 'C:'),
    # a local written through its address: the last CTA's row is outside C
    'local_written_through_its_address': (kernel(
        PRELUDE='idx = txl.alloc_local([1], "int32")\n    txl.assign(idx[0], txl.int32(0))\n'
                '    txl.ptx.st.b32(idx.ptr_to([0]), txl.int32(64))',
        ROW='cta * 8 + txl.cast(idx[0], "int64") // 8'), 'may write'),
    # a local element read through an inner loop's variable, which prints like the outer one that
    # stored it: CTA c also writes row c, CTA c - 1's row (a race between CTAs)
    'other_loop_variable_index': (SHADOW, 'another element'),
}



def full_report(mode, func, inputs):
    """mode's report on every CTA of the launch. racecheck's is judged as harness_check judges it: a planted race that
    stores zeros on zero inputs is found on other data (settle)."""
    import tirx_harness
    if mode != 'racecheck':
        return getattr(tirx_harness, mode)(func, inputs).to_dict()
    with patch.object(harness_check, 'representative_check', return_value=None):
        return harness_check.settle(mode, func, {'parameters': None}, func, inputs, {})


class CtaClassTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.path = Path(self.tmp.name) / 'kernel.py'

    def normalized(self, source, entry='gemm', parameters=('A', 'B', 'C')):
        self.path.write_text(source)
        return normalize_for_checks(load_kernel(self.path, entry=entry, parameters=parameters))[0]

    def full(self, func):
        inputs = {str(p.name): np.zeros((128, 128), dtype='uint16') for p in func.params}
        return {mode: full_report(mode, func, inputs)['verdict'] for mode in ('synccheck', 'racecheck')}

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

    def full_kinds(self, func):
        """The full launch's failure kind per checker, as harness_check.diagnostic gives it."""
        from harness_check import diagnostic
        inputs = {str(p.name): np.zeros((128, 128), dtype='uint16') for p in func.params}
        return {mode: diagnostic({'tool': mode, 'report': full_report(mode, func, inputs)})['failure_kind']
                for mode in ('synccheck', 'racecheck')}

    def gate_kinds(self, source):
        self.path.write_text(source)
        return {mode: check(self.path, mode)['failure_kind'] for mode in ('synccheck', 'racecheck')}

    def test_seeded_bugs_keep_their_full_launch_verdict(self):
        # A race inside the representatives' own execution is reported from the reduced launch
        # (checked_ctas set); one the analysis cannot prove per-CTA comes from the full launch.
        cases = {
            'intra_cta_race': (kernel(BARRIER='pass'), 1),  # a shared-memory race in every CTA
            # CTA 15 skips the barrier: its own class, so the reduced launch holds it
            'last_cta_race': (kernel(BARRIER='with txl.if_(cta != 15), txl.then_():\n            txl.cuda.cta_sync()'), 2),
            # two CTAs write the same row, each a row of its own of A
            'cross_cta_race': (kernel(ROW='cta // 2 * 8', FROM='cta * 8'), None),
            'last_cta_out_of_bounds': (kernel(ROW='cta * 8 + 8'), None),
        }
        for name, (source, checked) in cases.items():
            with self.subTest(name):
                gate, full = self.gate(source), self.full(self.normalized(source))
                self.assertEqual({m: v for m, (v, _) in gate.items()}, full)
                self.assertEqual(self.gate_kinds(source), self.full_kinds(self.normalized(source)))
                self.assertNotEqual(full['racecheck'], 'clean')
                self.assertEqual(gate['racecheck'][1], checked)

    def test_refusals(self):
        refused = {
            'cross_cta_race': (kernel(ROW='cta // 2 * 8'), 'share written bytes'),
            'out_of_bounds': (kernel(ROW='cta * 8 + 8'), 'outside'),
            'per_cta_values': (kernel(BARRIER='txl.cuda.cta_sync()\n        x = txl.local_scalar("int64", cta)\n'
                                              '        txl.ptx.mov.b64(x, x)'), 'shares a class'),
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

    def test_a_local_assigned_once_reads_as_its_value(self):
        for name, changes in PLAIN.items():
            with self.subTest(name):
                source = kernel(**changes)
                self.assertEqual(analyze_ctas(self.normalized(source))['classes'], 1)
                self.assertEqual(self.gate(source), {'synccheck': ('clean', 1), 'racecheck': ('clean', 1)})
                self.assertEqual(self.full(self.normalized(source)), {'synccheck': 'clean', 'racecheck': 'clean'})

    def test_any_other_local_still_splits_the_ctas(self):
        for name, (changes, classes) in NOT_PLAIN.items():
            with self.subTest(name):
                source = kernel(**changes)
                try:
                    found = analyze_ctas(self.normalized(source))['classes']
                except CtaRefuse:
                    found = None
                self.assertEqual(found, classes)
                gate, full = self.gate(source), self.full(self.normalized(source))
                self.assertEqual({mode: verdict for mode, (verdict, _) in gate.items()}, full)

    def test_a_local_access_by_pointer_still_reduces(self):
        """TIRx converts the pointer of an st.local and ld.local (tirx.cuda.cvta_generic_to_local)."""
        source = LOCAL_ACCESS
        for index, reps in (('0', [0]), ('tid % 8', [0]), ('cta % 3', [0, 1, 2])):
            with self.subTest(index):
                self.path.write_text(source.replace('INDEX', index))
                func = normalize_for_checks(load_kernel(self.path))[0]
                self.assertIn('cvta_generic_to_local', str(func))
                self.assertEqual(analyze_ctas(func)['reps'], reps)
                self.assertEqual(checker_compat.data_independent(func), (True, None))
        self.path.write_text(source.replace('INDEX', '0').replace('array.ptr_to([0]), word)', 'A.ptr_to([cta, tid]), word)'))
        with self.assertRaises(CtaRefuse):  # a global address that the conversion hides
            analyze_ctas(normalize_for_checks(load_kernel(self.path))[0])

    def test_only_the_proxy_fence_of_the_cta_reduces(self):
        for fence, checked in (('.shared::cta', 1), ('.shared::cluster', None), ('.global', None), ('', None)):
            for barrier, verdict in (('txl.cuda.cta_sync()\n        ', 'clean'), ('', 'error')):
                with self.subTest(fence=fence, barrier=barrier):
                    # The fence orders no warp after another: without the barrier the race stays.
                    source = kernel(BARRIER=f'{barrier}txl.ptx["fence.proxy.async{fence}"]()')
                    gate = self.gate(source)
                    self.assertEqual(gate['racecheck'], (verdict, checked))
                    self.assertEqual({mode: v for mode, (v, _) in gate.items()}, self.full(self.normalized(source)))

    def test_register_math_reduces_unless_its_result_is_an_address(self):
        for name in ('rsqrt.approx.ftz.f32', 'sqrt.rn.f32', 'lg2.approx.ftz.f32', 'neg.f32', 'abs.f32', 'log1p'):
            call = ('txl.assign(y, T.log1p({}))' if name == 'log1p' else f'txl.ptx["{name}"](y, {{}})')
            prelude = 'y = txl.local_scalar("float32")\n    '
            stored = 'txl.ptx.st.shared.b16(s.ptr_to([tid]), txl.cast(txl.cast(y, "int32"), "uint16"))'
            of_thread, of_cta = (call.format(f'txl.cast({v} + 1, "float32")') for v in ('tid', 'cta'))
            for case, changes, classes in (
                    ('a value of the thread', {'PRELUDE': prelude + of_thread,
                                               'EXTRA': 'txl.cuda.cta_sync()\n        ' + stored}, 1),
                    # A value of the CTA index: no two CTAs do the same work.
                    ('a value of the CTA index', {'PRELUDE': prelude + of_cta,
                                                  'EXTRA': 'txl.cuda.cta_sync()\n        ' + stored}, None),
                    ('a global row', {'PRELUDE': prelude + of_thread,
                                      'ROW': 'cta * 8 + (txl.cast(y, "int64") & 1)'}, None)):
                with self.subTest(name=name, case=case):
                    source = 'from tvm_tirx.script import tirx as T\n' + kernel(**changes)
                    try:
                        found = analyze_ctas(self.normalized(source))['classes']
                    except CtaRefuse:
                        found = None
                    self.assertEqual(found, classes)
                    gate, full = self.gate(source), self.full(self.normalized(source))
                    self.assertEqual({mode: verdict for mode, (verdict, _) in gate.items()}, full)
                    self.assertEqual({count for _, count in gate.values()}, {classes})

    def test_own_barriers_and_tensor_memory_check_the_full_launch(self):
        for name, changes in PIPES.items():
            with self.subTest(name):
                source = pipe(**changes)
                with self.assertRaisesRegex(CtaRefuse, 'operation tirx'):
                    analyze_ctas(self.normalized(source))
                verdict = 'clean' if name.startswith('correct') else 'error'
                self.assertEqual(self.gate(source), {'synccheck': (verdict, None), 'racecheck': (verdict, None)})

    def test_one_head_per_tile_keeps_the_full_launchs_verdict(self):
        inputs = {'Q': np.zeros((64, 8, 32), dtype='uint16'), 'O': np.zeros((64, 8, 32), dtype='uint16'),
                  'CU': np.concatenate([[0], np.cumsum(_LENGTHS)]).astype('int32')}
        import tirx_harness
        copies = lambda: {name: array.copy() for name, array in inputs.items()}
        for name, (changes, checked) in VARLENS.items():
            with self.subTest(name):
                func = self.normalized(varlen(**changes), 'varlen', ('Q', 'CU', 'O'))
                try:
                    found = analyze_ctas(func, {'CU': inputs['CU']})['classes']
                except CtaRefuse as error:
                    found = None
                    print(f'{name}: {error}')
                self.assertEqual(found, checked)
                for mode in ('synccheck', 'racecheck'):
                    # On zeros a race may write equal values: the gate then asks for a run on data (settle).
                    said = lambda report: (report['verdict'], bool((report.get('native') or {}).get('same_value_writes')))
                    full = said(getattr(tirx_harness, mode)(func, copies()).to_dict())
                    norm = {}
                    reduced = representative_check(mode, func, copies(), norm)
                    if name == 'correct':
                        self.assertEqual(full, ('clean', False))
                        self.assertEqual(norm['checked_ctas'], checked)
                    elif mode == 'racecheck':
                        self.assertNotEqual(full, ('clean', False))
                    if reduced is not None:
                        self.assertEqual(said(reduced), full)

    def test_a_view_that_counts_other_elements_checks_the_full_launch(self):
        """Index ranges prove blocks apart and in bounds only where every access counts the tensor's own elements."""
        store = 'txl.ptx.st.global_.b16(O.ptr_to([txl.cast(first + i, "int64"), HEAD, lane]), word)'
        word = '    word = txl.local_scalar("uint16")\n'
        def view(heads, shape, dtype, access):
            source = VARLEN.replace('grid=96', f'grid={12 * heads}').replace('cta // 8', f'cta // {heads}').replace(
                'cta % 8', f'cta % {heads}')
            for old, new in ((word, f'{word}    V = txl.decl_tensor({shape}, "{dtype}", '
                                    f'data=txl.reinterpret(O.data, ty=txl.Ptr("{dtype}")))\n'), (store, access)):
                self.assertEqual(source.count(old), 1)
                source = source.replace(old, new)
            return source
        gap = '\n' + ' ' * 16
        head = {'HEAD': 'head + 1'}
        cases = {
            # The same shape in bytes: a block's V row lies in the other head's O row. It hides a race.
            'a view of smaller elements': (view(2, (64, 8, 32), 'uint8', store + gap + (
                'txl.ptx.ld.global_.b8(word, V.ptr_to([txl.cast((first + i) * 2, "int64"), head * 2, lane]))')), head),
            # One more head than O holds: only the ninth block of the last rows writes past O.
            'a view larger than its tensor': (view(9, (64, 9, 32), 'uint16', store.replace('O.ptr_to', 'V.ptr_to')),
                                              {'SOURCE': 'Q.ptr_to([txl.cast(first + i, "int64"), 0, lane])'}),
            # The control: the same view with the tensor's own shape and element size still reduces.
            'a view of the same elements': (view(8, (64, 8, 32), 'uint16', store.replace('O.ptr_to', 'V.ptr_to')), {}),
        }
        lengths = {'a view of smaller elements': (9, 1, 0, 20), 'a view larger than its tensor': (17, 1, 0, 39)}
        for name, (source, changes) in cases.items():
            with self.subTest(name):
                for key, value in {**VARLEN_CLEAN, **changes}.items():
                    source = source.replace(key, value)
                func = self.normalized(source, 'varlen', ('Q', 'CU', 'O'))
                offsets = np.concatenate([[0], np.cumsum(lengths.get(name, _LENGTHS))]).astype('int32')
                if name not in lengths:
                    self.assertEqual(analyze_ctas(func, {'CU': offsets})['classes'], 12)
                    continue
                with self.assertRaisesRegex(CtaRefuse, 'views or byte offsets with an unknown index'):
                    analyze_ctas(func, {'CU': offsets})
                inputs = {'Q': np.zeros((64, 8, 32), dtype='uint16'), 'CU': offsets,
                          'O': np.zeros((64, 8, 32), dtype='uint16')}
                self.assertIsNone(representative_check('racecheck', func, inputs, {}))

    def test_random_data_is_never_reduced(self):
        func = self.normalized(varlen(), 'varlen', ('Q', 'CU', 'O'))
        inputs = {'Q': np.ones((64, 8, 32), dtype='float32'), 'O': np.zeros((64, 8, 32), dtype='uint16'),
                  'CU': np.concatenate([[0], np.cumsum(_LENGTHS)]).astype('int32')}
        self.assertIsNone(representative_check('racecheck', func, inputs, {}))

    def test_a_prefetch_is_a_bounded_read(self):
        prefetch = 'txl.ptx["cp.async.bulk.prefetch.L2.global"]({}, {})'
        for name, address, size, checked in (
                ('its own rows', 'A.ptr_to([cta * 8, 0])', 'txl.uint32(256)', 1),
                ('one row of an input for all', 'B.ptr_to([0, 0])', 'txl.uint32(256)', 1),
                ('past the last row', 'A.ptr_to([cta * 8 + 7, 0])', 'txl.uint32(512)', None),
                # Far outside: just past A may lie another buffer, which the checkers accept.
                ('outside in every CTA but the first', 'A.ptr_to([cta * 1000000, 0])', 'txl.uint32(256)', None),
                ("another CTA's output", 'C.ptr_to([(cta * 8 + 8) % 128, 0])', 'txl.uint32(256)', None),
                ('a size from the CTA index', 'A.ptr_to([cta * 8, 0])', 'txl.cast(cta * 16 + 16, "uint32")', None)):
            with self.subTest(name):
                source = kernel(EXTRA=prefetch.format(address, size))
                gate = self.gate(source)
                self.assertEqual({count for _, count in gate.values()}, {checked})
                self.assertEqual({mode: v for mode, (v, _) in gate.items()}, self.full(self.normalized(source)))

    def test_what_the_analysis_cannot_see_is_refused(self):
        for name, (source, reason) in UNSEEN.items():
            with self.subTest(name):
                with self.assertRaises(CtaRefuse) as refused:
                    analyze_ctas(self.normalized(source))
                self.assertIn(reason, str(refused.exception))
                gate, full = self.gate(source), self.full(self.normalized(source))
                self.assertEqual({m: v for m, (v, _) in gate.items()}, full)
                self.assertNotEqual(full['racecheck'], 'clean')
                self.assertEqual(gate['racecheck'][1], None)

    def test_class_terms_that_print_alike_stay_apart(self):
        # Two CTA-index terms over variables that print alike ("v - v"): v1 - v2 and v2 - v1 differ,
        # so each must be its own class term. A key by printed form and the sorted variables merged
        # them, so CTAs differing only in the second term would have shared a class.
        import tvm_tirx as tvm
        analysis = checker_compat._Analysis(self.normalized(kernel()))
        analysis.run()
        cta = next(v for v in analysis.lets.values()
                   if checker_compat._cls(v) == 'Call' and checker_compat._op(v) == 'tirx.cuda.block_idx')
        v1, v2 = tvm.ir.Var('v', 'int32'), tvm.ir.Var('v', 'int32')
        analysis.lets[checker_compat._key(v1)] = cta
        analysis.lets[checker_compat._key(v2)] = cta // 2
        analysis.key_terms.clear()
        analysis.collect_key(v1 - v2)
        analysis.collect_key(v2 - v1)
        self.assertEqual(len(analysis.key_terms), 2)
        # and the same term met twice is one
        analysis.collect_key(v1 - v2)
        self.assertEqual(len(analysis.key_terms), 2)

    def test_a_global_layout_is_refused(self):
        source = LAYOUT
        self.path.write_text(source)
        func = normalize_for_checks(load_kernel(self.path))[0]
        with self.assertRaises(CtaRefuse) as refused:
            analyze_ctas(func)
        self.assertIn('layout', str(refused.exception))

    def test_nonzero_inputs_and_analysis_faults_check_the_full_launch(self):
        func = self.normalized(kernel())
        inputs = {str(p.name): np.zeros((128, 128), dtype='uint16') for p in func.params}
        self.assertIsNotNone(representative_check('racecheck', func, dict(inputs), {}))
        inputs['A'][3, 3] = 1
        self.assertIsNone(representative_check('racecheck', func, inputs, {}))
        inputs['A'][3, 3] = 0
        checker_compat._PLANS.clear()  # the plan above is cached by the function's structure
        with patch('checker_compat.analyze_ctas', side_effect=RuntimeError('bug')):
            self.assertIsNone(representative_check('racecheck', func, inputs, {}))

    def test_scaled_search_usage_must_fit_the_limits(self):
        from checker_compat import _within_limits
        limits = {'max_total_events': 1000, 'max_wall_time_ms': 30000, 'max_backtrack_nodes': 100_000,
                  'max_schedules': 10_000, 'max_diagnostic_bytes': 16 * 2 ** 20}

        def report(verdict=None, **usage):
            return {'verdict': verdict, 'native': {'coverage': {'resource_usage': usage, 'resource_limits': limits}}}
        # The event counts add up over the CTAs of a class exactly.
        self.assertTrue(_within_limits(report(total_events=10), 100))
        self.assertFalse(_within_limits(report(total_events=10), 101))
        # The run's own wall time never decides: the same counts decide alike however long it took.
        self.assertTrue(_within_limits(report(total_events=10, wall_time_ms=10 ** 6), 100))
        # The full launch's search time is estimated from its counts: 4 ms per visited state, which
        # must stay within half the 30 s limit (3,750 visited states).
        self.assertTrue(_within_limits(report(backtrack_nodes=1, schedules=1), 3750))
        self.assertFalse(_within_limits(report(backtrack_nodes=1, schedules=1), 3751))
        # One concrete execution counts one schedule however many CTAs it runs.
        limits['max_schedules'] = 1
        self.assertTrue(_within_limits(report(schedules=1), 3000))
        # A clean result's effect journal is summarized, never over its limit; with findings it counts.
        self.assertTrue(_within_limits(report('clean', diagnostic_bytes=10 ** 6), 25))
        self.assertFalse(_within_limits(report('error', diagnostic_bytes=10 ** 6), 25))
        # A count this does not know, or a missing wall-time limit, refuses.
        self.assertFalse(_within_limits(report(new_counter=1), 1))
        del limits['max_wall_time_ms']
        self.assertFalse(_within_limits(report(total_events=1), 1))
        self.assertTrue(_within_limits({'native': {}}, 1000))


class ExactEvaluationTests(unittest.TestCase):
    def test_values_outside_their_type_refuse(self):
        from checker_compat import _fit
        for value, dtype in ((-1, 'uint32'), (2 ** 32, 'uint32'), (200, 'int8'), (-40000, 'int16'), (2 ** 31, 'int32')):
            with self.subTest(dtype=dtype, value=value), self.assertRaises(CtaRefuse):
                _fit(np.array([0, value]), dtype)
        for value, dtype in ((5, 'uint32'), (-128, 'int8'), (2 ** 31 - 1, 'int32'), (1, 'bool')):
            _fit(np.array([value]), dtype)
        with self.assertRaises(CtaRefuse):
            _fit(np.array([1.5]), 'float32')


class DisjointTests(unittest.TestCase):
    @staticmethod
    def disjoint(starts, owners, width):
        checker_compat._disjoint_across_ctas(
            *checker_compat._merged(np.array(starts), np.array(owners), width), 'C')

    def test_overlap_only_between_ctas(self):
        self.disjoint([0, 4, 100, 104, 8, 12, 108, 112], [0, 0, 0, 0, 1, 1, 1, 1], 4)
        self.disjoint([0, 0, 4], [0, 0, 1], 4)
        for starts, owners in (([0, 4, 6], [0, 0, 1]), ([0, 0], [0, 1]), ([8, 0, 100, 2], [0, 0, 1, 2])):
            with self.assertRaises(CtaRefuse):
                self.disjoint(starts, owners, 4)

    def test_agrees_with_a_byte_map(self):
        rng, seen = np.random.default_rng(0), {True: 0, False: 0}
        for _ in range(3000):
            pieces, users = [], {}
            for _ in range(rng.integers(1, 4)):  # one per site, of its own points and owners
                n, width = int(rng.integers(1, 7)), int(rng.choice([1, 2, 4, 8]))
                starts, owners = rng.integers(0, 90, n), rng.integers(0, 4, n)
                pieces.append(checker_compat._merged(starts, owners, width))
                for start, owner in zip(starts, owners):
                    for byte in range(start, start + width):
                        users.setdefault(byte, set()).add(owner)
            shared = any(len(u) > 1 for u in users.values())
            try:
                checker_compat._disjoint_across_ctas(*(np.concatenate(p) for p in zip(*pieces)), 'C')
                refused = False
            except CtaRefuse:
                refused = True
            self.assertEqual(refused, shared, pieces)
            seen[shared] += 1
        self.assertGreater(min(seen.values()), 300)


if __name__ == '__main__':
    unittest.main()
