"""Which kernels synccheck and racecheck run on random data too: python -m unittest test_data_dependence.

Requires the native TIRx/NumSim runtime (the sandbox image), not CI. checker_compat.data_independent must call a
kernel independent only when no data value can steer the checks; each construct that lets one through has a small
kernel here, next to a harmless twin. The defects behind such a construct were called clean on zero inputs.
"""
import os
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest import mock

import harness_check
from checker_compat import data_independent, normalize_for_checks
from factory_contract import load_kernel

TASKS = Path(__file__).with_name('tasks')
# Threads exchange a word through shared memory; STEP follows, with the word (data) in a register.
KERNEL = '''import tirx_kernels.tirx_lite as txl


@txl.kernel()
def gemm(
    A: txl.Tensor((128, 128), "bfloat16"),
    B: txl.Tensor((128, 128), "bfloat16"),
    C: txl.Tensor((128, 128), "bfloat16"),
):
    txl.device_entry(launch=txl.cuda.LaunchConfig(grid=16, block=64))
    tid = txl.thread_id()
    cta = txl.cta_id()
    pool = txl.smem_pool()
    s = pool.alloc((64,), "uint16")
    count = pool.alloc((1,), "uint32")
    held = txl.local_scalar("uint32")
    word = txl.local_scalar("uint16")
    row = txl.local_scalar("int32")
    unset = txl.local_scalar("uint16")
    txl.assign(row, cta * 8)
    txl.ptx.ld.global_.b16(word, A.ptr_to([cta * 8, tid]))
    txl.ptx.st.shared.b16(s.ptr_to([tid]), word)
    txl.cuda.cta_sync()
    txl.ptx.ld.shared.b16(word, s.ptr_to([(tid + 1) % 64]))
    STEP
    txl.ptx.st.global_.b16(C.ptr_to([cta * 8, tid]), word)
'''
POSITIVE = 'word > txl.uint16(5)'
UNDER = f'with txl.if_({POSITIVE}), txl.then_():\n        '
# A word of its own in shared memory, after the data, picks the row.
COUNT = ('txl.ptx.st.shared.u32(count.ptr_to([0]), txl.uint32(3), pred=tid == 0)\n    STORE\n    txl.cuda.cta_sync()\n    '
         'txl.ptx.ld.shared.u32(held, count.ptr_to([0]))\n    '
         'txl.ptx.ld.global_.b16(word, B.ptr_to([txl.cast(held, "int32"), tid]))')
# A stage of two rows of 32 words, advanced as txl.PipelineState does; WRAP is where it goes back to 0.
RING = ('stage = txl.local_scalar("int32")\n    txl.assign(stage, 0)\n    ' + COUNT.replace(
    'STORE', 'with txl.serial(5) as i:\n        '
             'txl.ptx.st.shared.b16(s.ptr_to([stage * 32 + tid % 32]), word, pred=tid < 32)\n        '
             'txl.cuda.cta_sync()\n        txl.assign(stage, stage + 1)\n        '
             'with txl.if_(stage == WRAP), txl.then_():\n            txl.assign(stage, 0)'))
# The same ring, its register first set by SET. From 3 it is never reset, and runs into the word.
PAST = RING.replace('WRAP', '2').replace('txl.assign(stage, 0)', 'SET', 1)
INDEX = 'txl.cast(word, "int32")'
# A thread asks for another cluster of the launch and reads the answer from shared memory; TAKEN runs if there is one.
TAKE = """handle = pool.alloc((4,), "uint32")
    done = pool.alloc((1,), "uint64")
    following = txl.local_scalar("uint32")
    ASK
    txl.query_cancel_first_ctaid_x(following, handle.ptr_to([0]))
    with txl.if_(following != txl.uint32(0xFFFFFFFF)), txl.then_():
        txl.ptx.st.global_.b16(C.ptr_to([txl.cast(following, "int32") * 8, tid]), word)"""
ASK = ('txl.ptx["clusterlaunchcontrol.try_cancel.async.shared::cta.mbarrier::complete_tx::bytes.b128"]('
       'handle.ptr_to([0]), done.ptr_to([0]))')
# Data in values only.
INDEPENDENT = {
    'nothing': 'pass',
    'a select': f'txl.assign(word, txl.Select({POSITIVE}, word, txl.uint16(0)))',
    'a register set under a branch on data': UNDER + 'txl.assign(word, txl.uint16(1))',
    'a register set in both branches on data': f'with txl.if_({POSITIVE}):\n        with txl.then_():\n            '
        'txl.assign(unset, txl.uint16(1))\n        with txl.else_():\n            '
        'txl.assign(unset, txl.uint16(2))\n    txl.assign(word, unset)',
    'a predicated register write': f'txl.ptx.mov.b16(word, txl.uint16(1), pred={POSITIVE})',
    'a register of its own inside the branch':
        UNDER + 'own = txl.local_scalar("uint16")\n        txl.assign(own, txl.uint16(3))\n        txl.assign(word, own)',
    'a branch on the thread': 'with txl.if_(tid < 32), txl.then_():\n        '
                              'txl.ptx.st.global_.b16(C.ptr_to([cta * 8 + 1, tid]), word)',
    'an address from shared memory next to the data': COUNT.replace('STORE', 'pass'),
    'an address from shared memory next to a ring of stages': RING.replace('WRAP', '2'),
    'the next cluster of the launch': TAKE.replace('ASK', ASK),
    'a pause': 'txl.cuda.nano_sleep(txl.uint32(8))',
    'an address from a register': 'txl.ptx.ld.global_.b16(word, B.ptr_to([row, tid]))',
}
DEPENDENT = {
    'an address': f'txl.ptx.ld.global_.b16(word, B.ptr_to([{INDEX} % 128, tid]))',
    'a store address': f'txl.ptx.st.global_.b16(C.ptr_to([{INDEX} % 128, tid]), word)',
    'an address through a register': f'txl.assign(row, {INDEX} % 128)\n    '
                                     'txl.ptx.ld.global_.b16(word, B.ptr_to([row, tid]))',
    'an address through a branch': UNDER + 'txl.assign(row, 3)\n    '
                                   'txl.ptx.ld.global_.b16(word, B.ptr_to([row, tid]))',
    'an address through shared memory':
        'txl.cuda.cta_sync()\n    txl.ptx.st.shared.b16(s.ptr_to([tid]), txl.uint16(1))\n    txl.cuda.cta_sync()\n    '
        f'txl.ptx.ld.shared.b16(word, s.ptr_to([tid]))\n    txl.ptx.ld.global_.b16(word, B.ptr_to([{INDEX}, tid]))',
    'an address through shared memory that data may overlap':
        COUNT.replace('STORE', 'txl.ptx.st.shared.b16(s.ptr_to([tid + 1]), word)'),
    'an address through shared memory that data may overlap somewhere':
        COUNT.replace('STORE', 'txl.ptx.st.shared.b16(s.ptr_to([row]), word)'),
    'an address through shared memory that a ring of stages may overlap': RING.replace('WRAP', '3'),
    'an address through shared memory that a ring set past its end overlaps':
        PAST.replace('SET', 'txl.assign(stage, 3)'),
    'an address through shared memory that a ring an instruction set past its end overlaps':
        PAST.replace('SET', 'txl.ptx.mov.s32(stage, 3)'),
    'the next cluster of the launch, with data over the answer':
        TAKE.replace('ASK', ASK + '\n    txl.ptx.st.shared.u32(handle.ptr_to([0]), txl.cast(word, "uint32"))'),
    'the next cluster of the launch, asked for under a branch':
        TAKE.replace('ASK', f'with txl.if_({POSITIVE}), txl.then_():\n        ' + ASK),
    'a pause under a branch': UNDER + 'txl.cuda.nano_sleep(txl.uint32(8))',
    'a pause as long as the data': 'txl.cuda.nano_sleep(txl.cast(word, "uint32"))',
    'an address through the output': f'txl.ptx.ld.global_.b16(word, C.ptr_to([row, tid]))\n    '
                                     f'txl.ptx.ld.global_.b16(word, B.ptr_to([{INDEX} % 128, tid]))',
    'a predicate': f'txl.ptx.st.global_.b16(C.ptr_to([cta * 8 + 1, tid]), word, pred={POSITIVE})',
    'a store under a branch': UNDER + 'txl.ptx.st.global_.b16(C.ptr_to([cta * 8 + 1, tid]), word)',
    'a load under a branch': UNDER + 'txl.ptx.ld.global_.b16(word, B.ptr_to([row, tid]))',
    'a barrier under a branch': UNDER + 'txl.cuda.cta_sync()',
    'a loop bound': f'with txl.serial({INDEX} % 4) as j:\n        txl.assign(word, txl.uint16(1))',
    'an integer divisor': f'txl.assign(row, 8 // {INDEX})',
    'a register that may be unset': UNDER + 'txl.assign(unset, txl.uint16(1))\n    txl.assign(word, unset)',
    'a register set in one branch on data only': f'with txl.if_({POSITIVE}):\n        with txl.then_():\n            '
        'txl.assign(word, txl.uint16(1))\n        with txl.else_():\n            '
        'txl.assign(unset, txl.uint16(2))\n    txl.assign(word, unset)',
    'a register that may be unset in a loop': 'with txl.serial(2) as i:\n        with txl.if_(i > 0), txl.then_():\n'
        '            txl.assign(word, unset)\n        ' + UNDER.replace('\n', '\n    ') + 'txl.assign(unset, txl.uint16(1))',
    'an unset register read under a branch': UNDER + 'txl.assign(word, unset)',
}
# Three shared arrays, the second behind the data: the word it holds decides whether threads wait for each other before
# they read what others wrote. STORE puts the data into the first; ARRAYS makes them.
WAIT = ('ARRAYS\n    with txl.if_(tid == 0), txl.then_():\n        '
        'txl.ptx.st.shared.u32(waits.ptr_to([0]), txl.uint32(0))\n    txl.cuda.cta_sync()\n    STORE\n    txl.cuda.cta_sync()\n    '
        'txl.ptx.ld.shared.u32(held, waits.ptr_to([0]))\n    '
        'txl.ptx.st.shared.u32(mark.ptr_to([tid]), txl.uint32(1))\n    '
        'with txl.if_(held == txl.uint32(0)), txl.then_():\n        txl.cuda.cta_sync()\n    '
        'txl.ptx.ld.shared.u32(held, mark.ptr_to([(tid + 1) % 64]))')
FIRST = 'first = txl.alloc_tensor((64,), "uint16", scope="shared", align=16)'
OWN = (FIRST + '\n    '
       'waits = txl.alloc_tensor((1,), "uint32", scope="shared", align=16)\n    '
       'mark = txl.alloc_tensor((64,), "uint32", scope="shared", align=16)')
FIRST_IN_POOL = 'first = pool.alloc((64,), "uint16")'
IN_POOL = (FIRST_IN_POOL + '\n    waits = pool.alloc((1,), "uint32")\n    '
           'mark = pool.alloc((64,), "uint32")')
LONGER = '\n    longer = txl.decl_tensor((128,), "uint16", data=first.data, scope="shared")'
PUT = 'txl.ptx.st.shared.b16(first.ptr_to([tid]), word)'
UNKNOWN = 'txl.ptx.mov.s32(row, 1)\n    ' + PUT.replace('tid', 'tid + row')
BEYOND = {
    'the next array': (OWN, PUT.replace('tid', 'tid + 1')),
    'the next array, through a longer view': (OWN + LONGER, PUT.replace('first', 'longer').replace('tid', 'tid + 1')),
    'the next array, at an index without a known range': (OWN, UNKNOWN),
    # The simulator places arrays in the order they are made: FIRST is before the kernel's pool, `waits` 260 bytes in.
    'a pool after the array': (IN_POOL.replace(FIRST_IN_POOL, 'pass'), PUT.replace('tid', 'tid + 67')),
    # Guards what held before: the parts of one pool are told apart by their bytes.
    'the next part of one pool': (IN_POOL, PUT.replace('tid', 'tid + 1')),
    'the next part of one pool, at an address cut to 8 bits': (IN_POOL, PUT.replace(
        'first.ptr_to([tid])', 'txl.cast(txl.cast(txl.cuda.cvta_generic_to_shared(first.ptr_to([tid])), "uint8"), "uint32")')),
    'the same bytes of the next CTA': (IN_POOL, 'txl.ptx.st.shared.b16(txl.ptr_byte_offset(waits.data, 1 << 24, '
                                                'ty=txl.Ptr("uint16", "shared.dyn")), word)'),
}
INSIDE = {'its own array': (OWN, PUT), 'its own part of a pool': (IN_POOL, PUT),
          'its own array, through a longer view': (OWN + LONGER, PUT.replace('first', 'longer'))}


def waits(arrays, store):
    source = KERNEL.replace('STEP', WAIT.replace('ARRAYS', arrays).replace('STORE', store))
    return source if 'first =' in source else source.replace('    pool =', f'    {FIRST}\n    pool =')


# A copy through a tensor map of 128-byte rows; the word at STEER, below what the copy brings or behind it, decides whether
# threads wait. ROWS x WIDE elements in a box, with a SWIZZLE; `first` has SIZE words.
COPY = """import tirx_kernels.tirx_lite as txl


@txl.kernel()
def gemm(
    A: txl.Tensor((128, 128), "bfloat16"),
    B: txl.Tensor((128, 128), "bfloat16"),
    C: txl.Tensor((128, 128), "bfloat16"),
):
    a_map = txl.stack_alloca("tensormap", 1)
    txl.cu_tensor_map_encode_tiled(a_map, "bfloat16", 2, A.data, 128, 128, 256, WIDE, ROWS, 1, 1, 0, SWIZZLE, 2, 0)
    txl.device_entry(launch=txl.cuda.LaunchConfig(grid=16, block=64))
    tid = txl.thread_id()
    cta = txl.cta_id()
    first = txl.alloc_tensor((SIZE,), "uint32", scope="shared", align=128)
    waits = txl.alloc_tensor((96,), "uint32", scope="shared", align=128)
    mark = txl.alloc_tensor((64,), "uint32", scope="shared", align=128)
    bar = txl.alloc_tensor((1,), "uint64", scope="shared", align=8)
    held = txl.local_scalar("uint32")
    txl.ptx.st.shared.u32(waits.ptr_to([tid]), txl.uint32(0))
    with txl.if_(tid == 0), txl.then_():
        txl.ptx.mbarrier.init.shared.b64(bar.ptr_to([0]), txl.uint32(1))
    txl.ptx.fence.mbarrier_init.release.cluster()
    txl.cuda.cta_sync()
    with txl.if_(tid == 0), txl.then_():
        txl.ptx.mbarrier.arrive.expect_tx.shared.b64(bar.ptr_to([0]), txl.uint32(BYTES))
        txl.ptx["cp.async.bulk.tensor.2d.shared::cluster.global.MODEmbarrier::complete_tx::bytes"](
            first.ptr_to([0]), txl.address_of(a_map), 0, ROW, bar.ptr_to([0]))
    txl.cuda.mbarrier_wait(bar.ptr_to([0]), 0)
    txl.cuda.cta_sync()
    txl.ptx.ld.shared.u32(held, STEER)
    txl.ptx.st.shared.u32(mark.ptr_to([tid]), txl.uint32(1))
    with txl.if_(held == txl.uint32(0)), txl.then_():
        txl.cuda.cta_sync()
    txl.ptx.ld.shared.u32(held, mark.ptr_to([(tid + 1) % 64]))
    txl.ptx.st.global_.b16(C.ptr_to([cta * 8, tid]), txl.cast(held, "uint16"))
"""


def copy(rows, size, steer, gather=False, wide=64, swizzle=0):
    values = {'ROWS': rows, 'SIZE': size, 'STEER': steer, 'WIDE': wide, 'SWIZZLE': swizzle,
              'MODE': 'tile::gather4.' if gather else '', 'ROW,': '0, 1, 2, 3,' if gather else '0,',
              'BYTES': 2 * wide * (4 if gather else rows)}
    source = COPY
    for name, value in values.items():
        source = source.replace(name, str(value))
    return source


COPIES = {  # {name: (kernel, is it shown)}
    'a gather, its first row': (copy(1, 128, 'first.ptr_to([0])', gather=True), False),
    'a gather, its second row': (copy(1, 128, 'first.ptr_to([33])', gather=True), False),
    'a gather that runs into the next array': (copy(1, 32, 'waits.ptr_to([1])', gather=True), False),
    'a gather inside its own array': (copy(1, 128, 'waits.ptr_to([1])', gather=True), True),
    'a box, its second row': (copy(4, 128, 'first.ptr_to([33])'), False),
    'a box that runs into the next array': (copy(4, 32, 'waits.ptr_to([1])'), False),
    'a box inside its own array': (copy(4, 128, 'waits.ptr_to([1])'), True),
    # Rows of 64 bytes are 128 apart under a 128-byte swizzle.
    'the last row of a swizzled box': (copy(4, 128, 'first.ptr_to([99])', wide=32, swizzle=3), False),
    'the same words without the swizzle': (copy(4, 128, 'first.ptr_to([99])', wide=32), True),
}
# What an instruction may touch at its shared address: (instruction, modifiers, operands, bytes), from the engine's
# source. matrix: memory_ops.rs, plan_raw_{ldmatrix,stmatrix}_access; bulk: raw_bulk_copy_layout; tensor: tensor_map.rs,
# tensor_map_geometry, tensor_map_shared_byte_offset, RawTmaG2cTransferPlan::gather4. None: any byte. Tensor memory
# (tcgen05.ld, .st, .cp) is data as a whole and has no bytes here.
WIDTHS = [
    ('ld', {'type': 'u8'}, {}, 1), ('ld', {'type': 'b128', 'sem': 'relaxed'}, {}, 16),
    ('ld_vec', {'type': 'u32', 'vec': 'v4'}, {}, 16), ('st_vec', {'type': 'b64', 'vec': 'v2'}, {}, 16),
    ('ld_vec', {'type': 'u32', 'vec': 'v16'}, {}, None), ('st', {'type': 'f16x2'}, {}, None),
    ('st', {'type': 'f32', 'stride': 'x2'}, {}, None), ('st', {}, {}, None),
    ('atom', {'type': 'f64'}, {}, 8), ('atom_exch', {'type': 'b128'}, {}, 16), ('red', {'type': 's32'}, {}, 4),
    *[(name, {'type': 'f32', 'vec': 'v4'}, {}, None) for name in (
        'ld_vec256', 'st_vec256', 'ldu', 'ldu_vec', 'ld_proxy_readonly', 'atom_half', 'atom_vec_f32', 'atom_vec_half',
        'atom_f32_noftz', 'atom_vec_f32_noftz', 'red_half', 'red_vec_f32', 'red_vec_half', 'red_f32_noftz',
        'red_vec_f32_noftz', 'cp_async_bulk_s2c', 'cp_async_bulk_s2g', 'cp_reduce_async_bulk_s2c',
        'cp_reduce_async_bulk_s2g', 'cp_async_bulk_tensor_s2g', 'cp_reduce_async_bulk_tensor')],
    ('ldmatrix', {'shape': 'm8n8', 'num': 'x4', 'trans': 'trans', 'type': 'b16'}, {}, 16),
    ('ldmatrix_m16n16_b8', {'shape': 'm16n16', 'num': 'x2', 'type': 'b8'}, {}, 16),
    ('ldmatrix_b8fmt', {'shape': 'm8n16', 'num': 'x4', 'dst_fmt': 'b8x16', 'src_fmt': 'b6x16_p32'}, {}, 16),
    ('stmatrix', {'shape': 'm8n8', 'num': 'x4', 'type': 'b16'}, {}, 16),
    ('stmatrix_m16n8_b8', {'shape': 'm16n8', 'num': 'x4', 'type': 'b8'}, {}, 16),
    ('ldmatrix', {'shape': 'm8n32', 'num': 'x4', 'type': 'b16'}, {}, None),
    ('cp_async_cg', {'src': 'global'}, {'cp_size': ('16',)}, 16), ('cp_async_ca_src_size', {}, {'cp_size': ('8',)}, 8),
    ('cp_async_bulk_g2s_cta', {'ignore_oob': 'ignore_oob', 'type': 'b128'}, {'size': ('256',)}, 256),
    ('cp_async_bulk_g2s_cluster', {'multicast': 'multicast::cluster'}, {'size': ('256',)}, 256),
    ('tcgen05_alloc', {'type': 'b32', 'cta_group': 'cta_group::2'}, {}, 4),
    ('clusterlaunchcontrol_try_cancel', {'multicast': 'multicast::cluster::all', 'type': 'b128'}, {}, 16),
    *[(f'cp_async_bulk_tensor_g2s_{to}', {'load_mode': mode, **more}, {'tmap': (1,)}, size)
      for to, more in (('cta', {}), ('cluster', {}), ('cluster', {'multicast': 'multicast::cluster'}))
      for mode, size in (('', (512, 128)), ('tile', (512, 128)), ('tile::gather4', (2048, 128)), ('im2col', None))],
]
EXCHANGE = ('txl.ptx.ld.shared.b16(unset, s.ptr_to([(tid + 1) % 64]))\n'
            'txl.ptx.st.shared.b16(s.ptr_to([tid]), unset)')
# {defect: (step, the check that finds it, the kind of its finding)}: nothing wrong on zero inputs.
DEFECTS = {
    'threads store to one row': (f'txl.ptx.st.global_.b16(C.ptr_to([(cta * 8 + {INDEX} % 2 * 8 + 1) % 128, tid]), word)',
                                 'racecheck', 'data_race'),
    # A search whose body only data starts reads the shared array and writes it again without a barrier between.
    'a write after a read in a branch on data': (UNDER + EXCHANGE.replace('\n', '\n        '), 'racecheck', 'data_race'),
    'a write after a read in a loop on data': (
        'txl.assign(row, 0)\n    with txl.while_(row < txl.cast(word % txl.uint16(4), "int32")):\n        '
        + EXCHANGE.replace('\n', '\n        ') + '\n        txl.assign(row, row + 1)', 'racecheck', 'data_race'),
    'a barrier some threads skip': (UNDER.replace('5', '0x8000') + 'txl.cuda.cta_sync()', 'synccheck',
                                    'warp_collective_divergence')}


class DataDependenceTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.path = Path(directory.name) / 'kernel.py'
        tasks = mock.patch.object(harness_check, 'TASKS', TASKS)
        tasks.start()
        self.addCleanup(tasks.stop)

    def analyze(self, source, entry='gemm', parameters=('A', 'B', 'C'), given=()):
        self.path.write_text(source)
        return data_independent(normalize_for_checks(load_kernel(self.path, entry=entry, parameters=parameters))[0], given)

    def test_data_in_values_only(self):
        for name, step in INDEPENDENT.items():
            with self.subTest(name):
                self.assertEqual(self.analyze(KERNEL.replace('STEP', step)), (True, None))

    def test_data_that_steers(self):
        for name, step in DEPENDENT.items():
            with self.subTest(name):
                shown, why = self.analyze(KERNEL.replace('STEP', step))
                self.assertFalse(shown)
                self.assertNotIn('Error', why)  # the analysis' own answer, not a fault

    def test_a_store_past_its_shared_array_may_reach_every_other(self):
        for cases, shown in ((BEYOND, False), (INSIDE, True)):
            for name, step in cases.items():
                with self.subTest(name):
                    found = self.analyze(waits(*step))
                    self.assertEqual(found[0], shown, found)

    def test_a_load_past_its_shared_array_may_read_every_other(self):
        # `mark`, right after `waits`, holds data.
        step = (OWN + '\n    txl.ptx.st.shared.u32(mark.ptr_to([tid]), txl.cast(word, "uint32"))\n    txl.cuda.cta_sync()\n    '
                'txl.ptx.ld.shared.u32(held, waits.ptr_to([INDEX]))\n    '
                'txl.ptx.ld.global_.b16(word, B.ptr_to([txl.cast(held, "int32"), tid]))')
        for index, shown in (('0', True), ('tid', False)):
            with self.subTest(index):
                found = self.analyze(KERNEL.replace('STEP', step.replace('INDEX', index)))
                self.assertEqual(found[0], shown, found)

    def test_a_copy_through_a_tensor_map(self):
        for name, (source, shown) in COPIES.items():
            with self.subTest(name):
                found = self.analyze(source)
                self.assertEqual(found[0], shown, found)

    def test_the_bytes_an_instruction_may_touch(self):
        from checker_compat import _BYTES, _MEMORY_PTX, _NO_BYTES, _DataFlow
        from tirx_harness.numsim.transpiler.ptx_dialect import PTX_SCHEMA_BY_OP_NAME
        flow = _DataFlow(SimpleNamespace(params=()), ())
        flow.boxes = {'map': (512, 128)}
        seen = set()
        with mock.patch.multiple(flow, create=True, value=lambda v: v, of=lambda labels: [('map', False)]):
            for name, modifiers, operands, size in WIDTHS:
                with self.subTest(name, **modifiers):
                    op = f'tirx.ptx.{name}'
                    call = SimpleNamespace(modifiers=modifiers, operands=operands)
                    self.assertEqual(flow.width(op, call), size)
                    if size is not None:
                        seen.add(op)
        # A new modifier of an instruction with a width has to be looked up in the engine first.
        for op in seen:
            for slot in PTX_SCHEMA_BY_OP_NAME[op].slots:
                self.assertTrue(slot.name in _NO_BYTES or set(slot.choices) <= _BYTES[slot.name], (op, slot.name))
        listed = {f'tirx.ptx.{row[0]}' for row in WIDTHS}
        same = {f'tirx.ptx.cp_async_{kind}{form}' for kind in ('ca', 'cg') for form in ('', '_src_size', '_ignore_src')}
        self.assertEqual({op for op, touched in _MEMORY_PTX.items() if any(touched)} - listed - same, set())

    def test_what_it_does_not_know_is_not_shown(self):
        import checker_compat
        with mock.patch.object(checker_compat, '_SYNC_CALLS', frozenset()):
            shown, why = self.analyze(KERNEL.replace('STEP', 'pass'))
        self.assertEqual((shown, 'cta_sync' in why), (False, True))
        with mock.patch.object(checker_compat, 'DATA_SECONDS', -1):
            self.assertFalse(self.analyze(KERNEL.replace('STEP', 'pass'))[0])
        self.assertFalse(data_independent(None)[0])

    def test_integer_inputs_are_no_data_until_the_kernel_writes_data_there(self):
        from test_control_inputs import kernel, spec_of
        names = tuple(spec_of('grouped_gemm')['parameters'])
        source = kernel('grouped_gemm')
        self.assertEqual(self.analyze(source, 'grouped_gemm', names, ['M_INDPTR']), (True, None))
        self.assertFalse(self.analyze(source, 'grouped_gemm', names)[0])
        written = source.replace('    word = ', '    txl.ptx.ld.global_.s32(last, Y.ptr_to([0, 0]))\n'
                                 '    txl.ptx.st.global_.s32(M_INDPTR.ptr_to([4]), last)\n    word = ', 1)
        written = written.replace('    word = txl.local_scalar("uint16")\n', '', 1).replace(
            '    s = txl', '    last = txl.local_scalar("int32")\n    word = txl.local_scalar("uint16")\n    s = txl', 1)
        self.assertFalse(self.analyze(written, 'grouped_gemm', names, ['M_INDPTR'])[0])

    def test_a_defect_that_data_reveals_is_found(self):
        for name, (step, mode, kind) in DEFECTS.items():
            with self.subTest(name), mock.patch.dict(os.environ, {'TIRX_TASK': 'gemm'}):
                self.path.write_text(KERNEL.replace('STEP', step))
                with mock.patch.object(harness_check, 'data_independent', lambda func, given: (True, None)):
                    before = harness_check.check(self.path, mode)
                self.assertEqual((before['status'], before['report']['verdict']), ('passed', 'clean'))
                after = harness_check.check(self.path, mode)
                self.assertEqual(after['failure_kind'], 'checker_findings', after)
                self.assertIn(kind, {finding['kind'] for finding in after['report']['findings']})
                self.assertEqual(after['report']['inputs'], "Checked with the public numsim case's values in A, B, C. "
                                 'With zeros in place of A, B, C the check found no defect.')

    def test_a_race_behind_data_stored_past_its_shared_array_is_found(self):
        self.path.write_text(waits(*BEYOND['the next array']))
        with mock.patch.dict(os.environ, {'TIRX_TASK': 'gemm'}):
            with mock.patch.object(harness_check, 'data_independent', lambda func, given: (True, None)):
                on_zeros = harness_check.check(self.path, 'racecheck')
            self.assertEqual((on_zeros['status'], on_zeros['report']['verdict']), ('passed', 'review'))
            result = harness_check.check(self.path, 'racecheck')
        self.assertEqual(result['failure_kind'], 'checker_findings', result)
        self.assertIn('data_race', {finding['kind'] for finding in result['report']['findings']})

    def test_the_second_run_has_the_lengths_the_first_passed_with(self):
        import tirx_harness
        from test_control_inputs import kernel
        # The second kernel holds the sequence lengths of the public case as constants: on the short ones the
        # sequences overlap in the output, and the check goes on to the public case's.
        fixed = {'SOURCE': 'Q.ptr_to([i, cta, tid])', 'BOUNDS': (
            'txl.ptx.ld.global_.s32(first, CU_SEQLENS.ptr_to([cta]))\n'
            '    txl.assign(last, first + txl.Select(cta == 0, 1000, txl.Select(cta == 1, 2048, 1048)))')}
        short, own = (0, 104, 104, 384), (0, 1000, 3048, 4096)
        for changes, lengths, said in (({}, [short, short], 'CU_SEQLENS = [0, 104, 104, 384]'),
                                       (fixed, [own, own], "the numsim case's CU_SEQLENS")):
            ran, real = [], tirx_harness.racecheck

            def racecheck(func, inputs):
                ran.append(tuple(inputs['CU_SEQLENS'].tolist()))
                return real(func, inputs)
            self.path.write_text(kernel('gdn_prefill', **changes))
            with (self.subTest(said), mock.patch.dict(os.environ, {'TIRX_TASK': 'gdn_prefill'}),
                  mock.patch.object(harness_check, 'data_independent', lambda func, given: (False, 'data')),
                  mock.patch.object(tirx_harness, 'racecheck', racecheck)):
                result = harness_check.check(self.path, 'racecheck')
                self.assertEqual((result['status'], ran[0], ran[-2:]), ('passed', short, lengths), result)
                self.assertIn(f' and {said}', result['report']['inputs'])

    def test_a_defect_on_lengths_the_kernel_accepted_counts(self):
        import tirx_harness
        from test_control_inputs import kernel
        race = {'verdict': 'error', 'findings': [{'kind': 'data_race', 'status': 'error', 'message': 'two threads'}]}
        stopped = {'verdict': 'incomplete', 'findings': [{'kind': 'analysis_incomplete', 'status': 'incomplete'}]}
        clean = {'verdict': 'clean', 'findings': []}
        short = [0, 104, 104, 384]
        self.path.write_text(kernel('gdn_prefill'))
        # What the short lengths give with random data; then the check's result and the lengths of its last run.
        for first, kind, on_short in ((race, 'checker_findings', True), (stopped, None, False),
                                      (RuntimeError('refused'), None, False)):
            ran = []

            def racecheck(func, inputs):
                lengths = inputs['CU_SEQLENS'].tolist()
                data = any(array.any() for name, array in inputs.items() if name != 'CU_SEQLENS')
                ran.append(lengths)
                found = first if data and lengths == short else clean
                if isinstance(found, Exception):
                    raise found
                return mock.Mock(to_dict=lambda: dict(found))
            with (self.subTest(str(first)), mock.patch.dict(os.environ, {'TIRX_TASK': 'gdn_prefill'}),
                  mock.patch.object(harness_check, 'data_independent', lambda func, given: (False, 'data')),
                  mock.patch.object(tirx_harness, 'racecheck', racecheck)):
                result = harness_check.check(self.path, 'racecheck')
                self.assertEqual((result.get('failure_kind'), ran[-1] == short), (kind, on_short), result)
                # The zeros ran on the short lengths only, whichever the random data ran on.
                data, zeros = result['report']['inputs'].split(' With zeros in place of ')
                self.assertIn(' and CU_SEQLENS = [0, 104, 104, 384]' if on_short else " and the numsim case's CU_SEQLENS", data)
                self.assertEqual(', and with CU_SEQLENS = [0, 104, 104, 384], the check found no defect.' in zeros, not on_short)

    def test_a_kernel_there_is_no_data_for_has_no_verdict(self):
        with (mock.patch.dict(os.environ, {'TIRX_TASK': 'gemm'}),
              mock.patch.object(harness_check, 'data_independent', lambda func, given: (False, 'data')),
              mock.patch.object(harness_check, 'data_inputs', lambda *_: ({}, None))):
            self.path.write_text(KERNEL.replace('STEP', 'pass'))
            result = harness_check.check(self.path, 'racecheck')
        self.assertEqual(result['failure_kind'], 'checker_unsupported', result)
        self.assertIn('no other data', result['error'])

    def test_an_independent_kernel_is_checked_as_before(self):
        with mock.patch.dict(os.environ, {'TIRX_TASK': 'gemm'}):
            self.path.write_text(KERNEL.replace('STEP', 'pass'))
            report = harness_check.check(self.path, 'racecheck')['report']
        self.assertEqual(report['verdict'], 'clean')
        self.assertNotIn('inputs', report)


if __name__ == '__main__':
    unittest.main()
