"""The integer inputs synccheck and racecheck run a registry task's kernel on: python -m unittest
test_control_inputs.

Requires the native TIRx/NumSim runtime (the sandbox image), not CI. Each task whose loops are steered by an
input has a small kernel of its signature here, with a shared-memory exchange inside those loops: a defect
planted in it was called clean on zero inputs and must be found on the task's own.
"""
import importlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

import harness_check
from checker_compat import analyze_ctas, normalize_for_checks
from factory_contract import load_kernel

TASKS = Path(__file__).with_name('tasks')
MODES = ('synccheck', 'racecheck')

# Threads exchange a word through shared memory once per trip of LOOP.
KERNEL = '''import tirx_kernels.tirx_lite as txl


@txl.kernel()
def ENTRY(PARAMS):
    txl.device_entry(launch=txl.cuda.LaunchConfig(grid=GRID, block=64))
    cta = txl.cta_id()
    tid = txl.thread_id()
    s = txl.smem_pool().alloc((64,), "uint16")
    word = txl.local_scalar("uint16")
    first = txl.local_scalar("int32")
    last = txl.local_scalar("int32")
    page = txl.local_scalar("int32")
    BOUNDS
    with txl.serial(LOOP) as i:
        txl.ptx.ld.global_.b16(word, SOURCE)
        txl.ptx.st.shared.b16(s.ptr_to([tid]), word)
        BARRIER
        txl.ptx.ld.shared.b16(word, s.ptr_to([(tid + 1) % 64]))
        txl.ptx.st.global_.b16(TARGET, word)
        txl.cuda.cta_sync()
'''
SEQUENCES = {'GRID': '3', 'LOOP': 'first, last', 'SOURCE': 'Q.ptr_to([i, 0, tid])',
             'TARGET': 'OUT.ptr_to([(i * 2048 + COLUMN) * 2])',
             'BOUNDS': 'txl.ptx.ld.global_.s32(first, CU_SEQLENS.ptr_to([cta]))\n'
                       '    txl.ptx.ld.global_.s32(last, CU_SEQLENS.ptr_to([cta + 1]))'}
STEERED = {
    'gdn_prefill': SEQUENCES,
    'kda_prefill': SEQUENCES,
    'grouped_gemm': {'GRID': '4', 'LOOP': 'first, last', 'SOURCE': 'X.ptr_to([i, tid])',
                     'TARGET': 'Y.ptr_to([i, COLUMN])',
                     'BOUNDS': 'txl.ptx.ld.global_.s32(first, M_INDPTR.ptr_to([cta]))\n'
                               '    txl.ptx.ld.global_.s32(last, M_INDPTR.ptr_to([cta + 1]))'},
    'paged_gqa_decode': {'GRID': '16', 'LOOP': '(last + 63) // 64', 'TARGET': 'O.ptr_to([cta, 0, COLUMN])',
                         'SOURCE': 'K_CACHE.ptr_to([page, 0, 0, tid])',
                         'BOUNDS': 'txl.ptx.ld.global_.s32(last, KV_LEN.ptr_to([cta]))'},
    'gqa_varlen_prefill': {**SEQUENCES, 'GRID': '7', 'TARGET': 'O.ptr_to([i, 0, COLUMN])'},
    'mla_decode': {'GRID': '16', 'LOOP': '(last + 63) // 64', 'TARGET': 'O.ptr_to([cta, 0, COLUMN])',
                   'SOURCE': 'CKV.ptr_to([page, 0, tid])',
                   'BOUNDS': 'txl.ptx.ld.global_.s32(last, KV_LEN.ptr_to([cta]))'},
}
# {defect: (changes, the check that finds it, the kind of its finding)}
DEFECTS = {'missing barrier': ({'BARRIER': 'pass'}, 'racecheck', 'data_race'),
           'race on the output': ({'COLUMN': 'tid // 2'}, 'racecheck', 'data_race'),
           'barrier some threads skip': ({'BARRIER': 'with txl.if_(tid < 32), txl.then_():\n            '
                                                     'txl.cuda.cta_sync()'}, 'synccheck', 'deadlock')}

# A row of a 128 x 128 state per thread, kept in shared memory and updated for every token.
STATE = '''import tirx_kernels.tirx_lite as txl


@txl.kernel()
def gdn_prefill(PARAMS):
    txl.device_entry(launch=txl.cuda.LaunchConfig(grid=3, block=128))
    cta = txl.cta_id()
    tid = txl.thread_id()
    pool = txl.smem_pool()
    state = pool.alloc((128, 128), "float32")
    key = pool.alloc((128,), "float32")
    word = txl.local_scalar("uint16")
    value = txl.local_scalar("float32")
    s0, s1, s2, s3 = (txl.local_scalar("float32") for _ in range(4))
    k0, k1, k2, k3 = (txl.local_scalar("float32") for _ in range(4))
    first = txl.local_scalar("int32")
    last = txl.local_scalar("int32")
    with txl.serial(32) as j:
        txl.ptx.ld.global_.v4.f32(s0, s1, s2, s3, S0.ptr_to([cta, 0, tid, 4 * j]))
        txl.ptx.st.shared.v4.f32(state.ptr_to([tid, 4 * j]), s0, s1, s2, s3)
    txl.ptx.ld.global_.s32(first, CU_SEQLENS.ptr_to([cta]))
    txl.ptx.ld.global_.s32(last, CU_SEQLENS.ptr_to([cta + 1]))
    with txl.serial(first, last) as i:
        txl.ptx.ld.global_.b16(word, K.ptr_to([i, 0, tid]))
        txl.ptx.cvt.f32.bf16(value, word)
        txl.ptx.st.shared.f32(key.ptr_to([tid]), value)
        txl.cuda.cta_sync()
        with txl.serial(64) as j:
            txl.ptx.ld.shared.v4.f32(s0, s1, s2, s3, state.ptr_to([tid, 4 * (j % 32)]))
            txl.ptx.ld.shared.v4.f32(k0, k1, k2, k3, key.ptr_to([4 * (j % 32)]))
            txl.ptx.st.shared.v4.f32(state.ptr_to([tid, 4 * (j % 32)]), s0 + k0, s1 + k1, s2 + k2, s3 + k3)
        txl.cuda.cta_sync()
    with txl.serial(32) as j:
        txl.ptx.ld.shared.v4.f32(s0, s1, s2, s3, state.ptr_to([tid, 4 * j]))
        txl.ptx.st.global_.v4.f32(OUT.ptr_to([16777216 + (cta * 2048 + tid) * 512 + 16 * j]), s0, s1, s2, s3)
'''

# racecheck of a gdn_prefill kernel in a process of its own: its verdict, inputs and peak memory.
PEAK = '''import json, re, sys
import harness_check
from test_control_inputs import TASKS
harness_check.TASKS = TASKS
report = harness_check.check(sys.argv[1], 'racecheck')['report']
peak = int(re.search(r'VmHWM:\\s*(\\d+)', open('/proc/self/status').read())[1]) / 2**20
print(json.dumps([report['verdict'], report.get('inputs'), peak]))
'''


def spec_of(task):
    return json.loads((TASKS / f'{task}.json').read_text())


def oracle_of(task):
    return importlib.import_module(spec_of(task)['oracle']['module'].removesuffix('.py'))


def params_of(task):
    return ', '.join(f'{name}: txl.Tensor({shape}, "{dtype}")' for name, (_, shape, dtype, _) in
                     zip(spec_of(task)['parameters'], oracle_of(task).BUFFERS))


def kernel(task, entry=None, **changes):
    spec = spec_of(task)
    source = KERNEL
    if task in ('paged_gqa_decode', 'mla_decode'):
        source = source.replace('        txl.ptx.ld.global_.b16(word, SOURCE)',
                                '        txl.ptx.ld.global_.s32(page, PAGE_TABLE.ptr_to([cta, i]))\n'
                                '        txl.ptx.ld.global_.b16(word, SOURCE)')
    fields = {**STEERED[task], 'BARRIER': 'txl.cuda.cta_sync()', **{k: v for k, v in changes.items() if k != 'COLUMN'},
              'PARAMS': params_of(task), 'ENTRY': entry or spec['entry']}
    for name, value in fields.items():
        source = source.replace(name, value)
    return source.replace('COLUMN', changes.get('COLUMN', 'tid'))


class ControlInputTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.path = Path(directory.name) / 'kernel.py'
        tasks = mock.patch.object(harness_check, 'TASKS', TASKS)
        tasks.start()
        self.addCleanup(tasks.stop)

    def check(self, task, source, mode, entry=None, zeros=False):
        """The check's result; zeros: on the all-zero inputs it had before."""
        self.path.write_text(source)
        with mock.patch.dict(os.environ, {'TIRX_TASK': task}):
            if zeros:
                with (mock.patch.object(harness_check, 'control_input_runs', lambda func, spec, zeros: [(zeros, None)]),
                      mock.patch.object(harness_check, 'data_independent', lambda func, given: (True, None))):
                    return harness_check.check(self.path, mode, entry)
            return harness_check.check(self.path, mode, entry)

    def test_defects_inside_the_steered_loops_are_found(self):
        for task in STEERED:
            with self.subTest(task, defect=None):
                for mode in MODES:
                    result = self.check(task, kernel(task), mode)
                    self.assertEqual((result['status'], result['report']['verdict']), ('passed', 'clean'), result)
            for defect, (changes, mode, kind) in DEFECTS.items():
                with self.subTest(task, defect=defect):
                    before = self.check(task, kernel(task, **changes), mode, zeros=True)
                    self.assertEqual((before['status'], before['report']['verdict']), ('passed', 'clean'))
                    self.assertNotIn('inputs', before['report'])
                    after = self.check(task, kernel(task, **changes), mode)
                    self.assertEqual((after['status'], after['report']['verdict']), ('failed', 'error'), after)
                    self.assertIn(kind, {finding['kind'] for finding in after['report']['findings']})

    def test_an_error_on_the_short_inputs_needs_one_on_the_tasks_own(self):
        # The sequence lengths are the contract's: a kernel may hold them as constants, and on other lengths its
        # sequences then overlap in the output, each with a value of its own.
        own = {'SOURCE': 'Q.ptr_to([i, cta, tid])'}
        fixed = ('txl.ptx.ld.global_.s32(first, CU_SEQLENS.ptr_to([cta]))\n'
                 '    txl.assign(last, first + txl.Select(cta == 0, 1000, txl.Select(cta == 1, 2048, 1048)))')
        result = self.check('gdn_prefill', kernel('gdn_prefill', BOUNDS=fixed, **own), 'racecheck')
        self.assertEqual((result['status'], result['report']['verdict']), ('passed', 'clean'), result)
        self.assertIn("the numsim case's CU_SEQLENS", result['report']['inputs'])
        short = {'CU_SEQLENS': oracle_of('gdn_prefill').CU}
        with mock.patch.object(oracle_of('gdn_prefill'), 'CHECK_INPUTS', short):  # the short run is the task's own
            result = self.check('gdn_prefill', kernel('gdn_prefill', BOUNDS=fixed, **own), 'racecheck')
        self.assertIn('CU_SEQLENS = [0, 1000, 3048, 4096]', result['report']['inputs'])
        # A kernel that is clean on the short inputs ends there.
        result = self.check('gdn_prefill', kernel('gdn_prefill'), 'racecheck')
        self.assertIn('CU_SEQLENS = [0, 104, 104, 384]', result['report']['inputs'])
        # A test kernel (--entry) too.
        result = self.check('gdn_prefill', kernel('gdn_prefill', entry='part'), 'racecheck', entry='part')
        self.assertIn('CU_SEQLENS = [0, 104, 104, 384]', result['report']['inputs'])

    def test_the_short_sequences_have_a_third_chunk_of_128(self):
        # Where a kernel with two buffers comes back to the first.
        chunks = {'LOOP': '(last - first + 127) // 128', 'TARGET': 'OUT.ptr_to([((first + i) * 2048 + COLUMN) * 2])'}
        for task in ('gdn_prefill', 'kda_prefill'):
            clean = self.check(task, kernel(task, **chunks), 'racecheck')
            self.assertEqual(clean['report']['verdict'], 'clean', clean)
            self.assertIn('[0, 104, 104, 384]', clean['report']['inputs'])
            broken = kernel(task, **chunks, BARRIER='with txl.if_(i < 2), txl.then_():\n            txl.cuda.cta_sync()')
            self.assertEqual(self.check(task, broken, 'racecheck')['failure_kind'], 'checker_findings')

    def test_a_state_in_shared_memory_fits(self):
        # Racecheck's memory grows with a CTA's shared-memory accesses once they pass 2^18 (gdn_prefill_reference
        # CHECK_INPUTS): a kernel of the kind that ran out of it, on 3 CTAs in place of 48. It peaks at 1.0 GB, and
        # at 1.9 GB on sequences of 360, 256 and 152 tokens.
        self.path.write_text(STATE.replace('PARAMS', params_of('gdn_prefill')))
        checked = subprocess.run([sys.executable, '-c', PEAK, str(self.path)], capture_output=True, text=True,
                                 cwd=Path(__file__).parent, env={**os.environ, 'TIRX_TASK': 'gdn_prefill'})
        self.assertEqual(checked.returncode, 0, checked.stderr[-2000:])
        verdict, inputs, peak_gb = json.loads(checked.stdout.splitlines()[-1])
        self.assertEqual(verdict, 'clean')
        self.assertIn('[0, 104, 104, 384]', inputs)
        self.assertLess(peak_gb, 1.4)

    def test_a_test_kernel_gets_the_values_of_the_buffers_it_declares(self):
        broken = kernel('grouped_gemm', entry='part', BARRIER='pass')
        result = self.check('grouped_gemm', broken, 'racecheck', entry='part')
        self.assertEqual(result['failure_kind'], 'checker_findings', result)
        # Under another name an integer parameter is not the task's buffer: zeros, and the report says so.
        result = self.check('grouped_gemm', broken.replace('M_INDPTR', 'BOUND'), 'racecheck', entry='part')
        self.assertEqual(result['report']['verdict'], 'clean', result)
        self.assertIn('; BOUND: zeros.', result['report']['inputs'])
        # The task's own entry takes its buffers by position, whatever their names.
        result = self.check('grouped_gemm', kernel('grouped_gemm', BARRIER='pass').replace('M_INDPTR', 'BOUND'), 'racecheck')
        self.assertEqual(result['failure_kind'], 'checker_findings', result)

    def test_nonzero_inputs_check_every_cta(self):
        # On zero inputs a reduced launch stands for the 16 CTAs of this kernel. On the task's own, only the last
        # CTA, which the reduced launch leaves out, reads the page number that skips the barrier.
        task = 'paged_gqa_decode'
        last = int(oracle_of(task).numsim_case()[1]['PAGE_TABLE'][15, 0])
        one = {'BOUNDS': 'txl.ptx.ld.global_.s32(last, KV_LEN.ptr_to([0]))', 'LOOP': '(last + 4095) // 4096'}
        source = kernel(task, **one)
        broken = kernel(task, **one, BARRIER=f'with txl.if_(page != {last}), txl.then_():\n            '
                                             'txl.cuda.cta_sync()')
        for text in (source, broken):
            reps = analyze_ctas(normalize_for_checks(self.load(task, text))[0])['reps']
            self.assertNotIn(15, reps)
            zeros = self.check(task, text, 'racecheck', zeros=True)['report']
            self.assertEqual(zeros['verdict'], 'clean')
            self.assertEqual(zeros['analysis_normalization'].get('checked_ctas'), len(reps))
        clean = self.check(task, source, 'racecheck')['report']
        self.assertEqual(clean['verdict'], 'clean')
        self.assertNotIn('checked_ctas', clean['analysis_normalization'])
        self.assertEqual(self.check(task, broken, 'racecheck')['failure_kind'], 'checker_findings')

    def load(self, task, source):
        self.path.write_text(source)
        return load_kernel(self.path, entry=spec_of(task)['entry'], parameters=tuple(spec_of(task)['parameters']))


if __name__ == '__main__':
    unittest.main()
