"""Manual pinned-runtime regressions: python -m unittest test_checker_diagnostics.

Requires the native TIRx/NumSim runtime (or diagnostics Docker image), not CI.
"""
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import numpy as np
from factory_contract import load_kernel
from checker_compat import CheckerUnsupportedError, normalize_for_checks
from harness_check import diagnostic, check
from tirx_harness.numsim.transpiler.frontend import analyze

from test_rc0 import SOURCE

class DiagnosticsTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.path = Path(self.tmp.name) / 'kernel.py'

    def load(self, source=SOURCE):
        self.path.write_text(source)
        return load_kernel(self.path)

    def test_scalar_lowering_preserves_original(self):
        f = self.load()
        original = f.script()
        normalized, meta = normalize_for_checks(f)
        self.assertEqual(f.script(), original)
        self.assertEqual(meta['vectorized_loops_scalarized'], 1)
        self.assertEqual(analyze(normalized).unsupported, ())
        self.assertTrue(analyze(f).unsupported)

    def test_removed_storage_sync_is_trace_error(self):
        self.path.write_text(SOURCE.replace('T.cuda.cta_sync()', 'T.tvm_storage_sync("shared")'))
        result = check(self.path, 'synccheck')
        self.assertEqual(result['failure_kind'], 'trace_error')
        self.assertIn('tvm_storage_sync', result['error'])

    def test_unsafe_vectorized_forms_remain_unsupported(self):
        for statement in ('s[t*2] = A[t//8,t%8]',
                          's[t*2+j] = s[t*2+j+1]',
                          'T.cuda.cta_sync()'):
            with self.subTest(statement=statement):
                source = SOURCE.replace('s[t*2+j] = A[(t*2+j)//8,(t*2+j)%8]', statement)
                with self.assertRaises(CheckerUnsupportedError):
                    normalize_for_checks(self.load(source))

    def test_race_stays_visible(self):
        import tirx_harness
        for barrier, expected in ((True, 'clean'), (False, 'error')):
            source = SOURCE if barrier else SOURCE.replace('    T.cuda.cta_sync()\n', '')
            func, _ = normalize_for_checks(self.load(source))
            inputs = {str(p.name):np.zeros((8,8), dtype='uint16') for p in func.params}
            report = tirx_harness.racecheck(func, inputs).to_dict()
            self.assertEqual(report['verdict'], expected, report)

    def test_numerics_preserve_vectorized_copy(self):
        from tirx_harness.numsim import Engine, transpile
        func, _ = normalize_for_checks(self.load())
        a = np.arange(64, dtype='uint16').reshape(8,8)
        result = Engine().run(transpile(func), {'A':a,'B':a.copy(),'C':np.zeros_like(a)}, outputs=['C'])
        np.testing.assert_array_equal(np.asarray(result.outputs['C']).reshape(8,8), np.roll(a.ravel(),32).reshape(8,8))

    def test_concrete_bounds_witness_and_guarded_access(self):
        source=SOURCE.replace('s[t*2+j] =', 's[t*2+j+64] =')
        self.path.write_text(source)
        self.assertEqual(check(self.path,'racecheck')['failure_kind'],'checker_findings')
        # A guarded unreachable store must not be diagnosed as a real access.
        source=SOURCE.replace('        s[t*2+j] =', '        if t < 0:\n            s[t*2+j+64] =')
        source=source[:source.index('    T.cuda.cta_sync()')].replace('T.vectorized(2)','T.serial(2)')
        self.path.write_text(source)
        self.assertEqual(check(self.path,'racecheck')['status'],'passed')

    def test_compiler_fallback_requires_independent_evidence(self):
        from cpu_gate import preflight
        for error,trace,expected in [('Unknown threadscope tx','thread_storage_scope.h','compile_error'),
                                     ('Unknown threadscope tx','unrelated backend','checker_unsupported'),
                                     ('missing nvcc','thread_storage_scope.h','checker_unsupported'),
                                     (None,None,'checker_unsupported')]:
            def result(path,tool):
                if tool=='dump':
                    return dict(source_sha256='same',status='failed' if error else 'passed',
                                failure_kind='compile_error' if error else None,error=error,traceback=trace)
                return dict(tool=tool,source_sha256='same',status='unsupported',
                            failure_kind='checker_unsupported',report={'verdict':'incomplete'})
            with patch('cpu_gate.check',side_effect=result):
                for item in preflight('file').values():
                    self.assertEqual(item['failure_kind'],expected)
                    self.assertEqual(item['report']['verdict'],'incomplete')

    def test_alignment_requires_source_linked_native_fault(self):
        text='warp 0 failed: kernel:0/warp:0/seq:4/source:op:98/loops:[] kind:load active_mask:0xffffffff: load requires 4-byte alignment on lane 1'
        for op,msg,expected in [('tirx.ptx.ld_vec',text,'checker_findings'),
                                ('',text,'checker_execution'),('tirx.ptx.ld_vec','engine timed out','checker_execution')]:
            finding={'kind':'engine_error','message':msg,'details':{'operation':{'source':{'op_name':op}}}}
            r=diagnostic({'tool':'racecheck','report':{'verdict':'error','findings':[finding]}})
            self.assertEqual(r['failure_kind'],expected)

    def test_refolding_requires_equal_expansion_and_preserves_race(self):
        from checker_compat import checked_loop_form
        import tirx_harness
        source = """import tirx_kernels.tirx_lite as txl
@txl.kernel()
def gemm(A: txl.Tensor((128,128),'bfloat16'), B: txl.Tensor((128,128),'bfloat16'), C: txl.Tensor((128,128),'bfloat16')):
    txl.device_entry(launch=txl.cuda.LaunchConfig(grid=1,block=32))
    t = txl.thread_id()
    reg = txl.alloc_local([1], 'uint16')
    for j in range(64):
        for k in range(64):
            txl.ptx['ld.global.u16'](reg[0], A.ptr_to([t,k]))
            txl.ptx['st.global.u16'](C.ptr_to([0,j]),reg[0])
"""
        f = self.load(source)
        params = dict(entry='gemm',parameters=('A','B','C'))
        with patch('factory_contract.load_kernel',return_value=self.load(SOURCE)):
            original,count = checked_loop_form(self.path,source,f,**params)
            self.assertEqual(count,0)
            self.assertTrue(original.same_as(f))
        compact,count = checked_loop_form(self.path,source,f,**params)
        self.assertEqual(count,2)
        inputs={str(p.name):np.zeros((128,128),dtype='uint16') for p in compact.params}
        report=tirx_harness.racecheck(compact,inputs).to_dict()
        self.assertTrue(any(x['kind']=='data_race' for x in report['findings']),report['verdict'])

    def test_status_distinguishes_missing_coverage(self):
        for verdict, kind in (('incomplete','checker_unsupported'),('review','checker_findings'),('clean',None)):
            self.assertEqual(diagnostic({'tool':'racecheck','report':{'verdict':verdict}})['failure_kind'], kind)
        self.assertEqual(diagnostic({'tool':'numsim','report':{'ok':False}})['failure_kind'], 'numerical_mismatch')

if __name__ == '__main__':
    unittest.main()
