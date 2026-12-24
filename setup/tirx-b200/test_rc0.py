"""Focused split-runtime regressions; run in the pinned rc0 environment."""
import json
import tempfile
import unittest
from pathlib import Path

from factory_contract import validate
from harness_check import check

SOURCE = '''from tvm_tirx.script import tirx as T
@T.function
def gemm(A: T.Tensor((8,8), "bfloat16"), B: T.Tensor((8,8), "bfloat16"), C: T.Tensor((8,8), "bfloat16")):
    T.device_entry(launch=T.cuda.LaunchConfig(grid=1, block=32))
    t = T.cuda.thread_idx("x")
    s = T.alloc_shared((64,), "bfloat16")
    for j in T.vectorized(2):
        s[t*2+j] = A[(t*2+j)//8,(t*2+j)%8]
    T.cuda.cta_sync()
    for j in T.serial(2):
        C[(t*2+j)//8,(t*2+j)%8] = s[((t+16)%32)*2+j]
'''
# The same kernel with the gemm task's buffers: the checks of the task's kernel refuse others (harness_check.check_declared).
TASK_SOURCE = SOURCE.replace('(8,8)', '(128,128)')

class SplitRuntimeTests(unittest.TestCase):
    def run_check(self, source, tool):
        with tempfile.TemporaryDirectory() as d:
            path=Path(d)/'kernel.py';path.write_text(source)
            return check(path,tool)

    def test_vectorized_shared_handoff(self):
        for tool in ('synccheck','racecheck'):
            with self.subTest(tool=tool):
                r=self.run_check(TASK_SOURCE,tool)
                self.assertEqual(r['status'],'passed',r)

    def test_other_buffers_than_the_tasks_are_refused(self):
        for tool in ('synccheck','racecheck'):
            with self.subTest(tool=tool):
                r=self.run_check(SOURCE,tool)
                self.assertEqual(r['failure_kind'],'trace_error',r)
                self.assertIn('this kernel declares bfloat16 of shape [8, 8]',r['error'])

    def test_race_is_not_clean(self):
        r=self.run_check(TASK_SOURCE.replace('    T.cuda.cta_sync()\n',''),'racecheck')
        self.assertEqual(r['failure_kind'],'checker_findings',r)

    def test_divergent_barrier_is_not_clean(self):
        r=self.run_check(TASK_SOURCE.replace('    T.cuda.cta_sync()', '    if t == 0:\n        T.cuda.cta_sync()'),'synccheck')
        self.assertEqual(r['failure_kind'],'checker_findings',r)

    def test_out_of_bounds_is_not_clean(self):
        r=self.run_check(TASK_SOURCE.replace('s[t*2+j] =','s[t*2+j+64] ='),'racecheck')
        self.assertEqual(r['failure_kind'],'checker_findings',r)

    def test_bad_api_reports_trace_error(self):
        r=self.run_check(TASK_SOURCE.replace('T.cuda.cta_sync()', 'T.no_such_operation()'),'synccheck')
        self.assertEqual(r['failure_kind'],'trace_error',r)
        self.assertIn('no_such_operation',r['error'])

    def test_host_execution_rejected(self):
        with self.assertRaises(ValueError):
            validate('import os\n'+SOURCE)

    def test_numerical_mismatch_remains_visible(self):
        # NumSim runs the task's own inputs, so this kernel has the task's 128x128 buffers.
        copies='''from tvm_tirx.script import tirx as T
@T.function
def gemm(A: T.Tensor((128,128), "bfloat16"), B: T.Tensor((128,128), "bfloat16"), C: T.Tensor((128,128), "bfloat16")):
    T.device_entry(launch=T.cuda.LaunchConfig(grid=128, block=128))
    b, t = T.cuda.block_idx("x"), T.cuda.thread_idx("x")
    C[b,t] = A[b,t]
'''
        r=self.run_check(copies,'numsim')
        self.assertEqual(r['failure_kind'],'numerical_mismatch',r)
        self.assertGreater(r['report']['failed_elements'],0)

if __name__=='__main__':unittest.main()
