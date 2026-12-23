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
}
# {defect: (changes, the check that finds it, the kind of its finding)}
DEFECTS = {'missing barrier': ({'BARRIER': 'pass'}, 'racecheck', 'data_race'),
           'race on the output': ({'COLUMN': 'tid // 2'}, 'racecheck', 'data_race'),
           'barrier some threads skip': ({'BARRIER': 'with txl.if_(tid < 32), txl.then_():\n            '
                                                     'txl.cuda.cta_sync()'}, 'synccheck', 'deadlock')}


def spec_of(task):
    return json.loads((TASKS / f'{task}.json').read_text())


def oracle_of(task):
    return importlib.import_module(spec_of(task)['oracle']['module'].removesuffix('.py'))


def kernel(task, entry=None, **changes):
    spec = spec_of(task)
    params = ', '.join(f'{name}: txl.Tensor({shape}, "{dtype}")' for name, (_, shape, dtype, _) in
                       zip(spec['parameters'], oracle_of(task).BUFFERS))
    source = KERNEL
    if task == 'paged_gqa_decode':
        source = source.replace('        txl.ptx.ld.global_.b16(word, SOURCE)',
                                '        txl.ptx.ld.global_.s32(page, PAGE_TABLE.ptr_to([cta, i]))\n'
                                '        txl.ptx.ld.global_.b16(word, SOURCE)')
    fields = {**STEERED[task], 'BARRIER': 'txl.cuda.cta_sync()', **{k: v for k, v in changes.items() if k != 'COLUMN'},
              'PARAMS': params, 'ENTRY': entry or spec['entry']}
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
                with mock.patch.object(harness_check, 'control_input_runs', lambda func, spec, zeros: [(zeros, None)]):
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
        # sequences then overlap in the output.
        fixed = ('txl.ptx.ld.global_.s32(first, CU_SEQLENS.ptr_to([cta]))\n'
                 '    txl.assign(last, first + txl.Select(cta == 0, 1000, txl.Select(cta == 1, 2048, 1048)))')
        result = self.check('gdn_prefill', kernel('gdn_prefill', BOUNDS=fixed), 'racecheck')
        self.assertEqual((result['status'], result['report']['verdict']), ('passed', 'clean'), result)
        self.assertIn("the numsim case's CU_SEQLENS", result['report']['inputs'])
        short = {'CU_SEQLENS': oracle_of('gdn_prefill').CU}
        with mock.patch.object(oracle_of('gdn_prefill'), 'CHECK_INPUTS', short):  # the short run is the task's own
            result = self.check('gdn_prefill', kernel('gdn_prefill', BOUNDS=fixed), 'racecheck')
        self.assertIn('CU_SEQLENS = [0, 1000, 3048, 4096]', result['report']['inputs'])
        # A kernel that is clean on the short inputs ends there.
        result = self.check('gdn_prefill', kernel('gdn_prefill'), 'racecheck')
        self.assertIn('CU_SEQLENS = [0, 360, 616, 768]', result['report']['inputs'])
        # A test kernel (--entry) too.
        result = self.check('gdn_prefill', kernel('gdn_prefill', entry='part'), 'racecheck', entry='part')
        self.assertIn('CU_SEQLENS = [0, 360, 616, 768]', result['report']['inputs'])

    def test_a_test_kernel_gets_the_values_of_the_buffers_it_declares(self):
        broken = kernel('grouped_gemm', entry='part', BARRIER='pass')
        result = self.check('grouped_gemm', broken, 'racecheck', entry='part')
        self.assertEqual(result['failure_kind'], 'checker_findings', result)
        # Under another name an integer parameter is not the task's buffer: zeros, as before.
        result = self.check('grouped_gemm', broken.replace('M_INDPTR', 'BOUND'), 'racecheck', entry='part')
        self.assertEqual(result['report']['verdict'], 'clean', result)
        self.assertNotIn('inputs', result['report'])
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
