"""Manual pinned-runtime regressions: python -m unittest test_checker_diagnostics.

Requires the native TIRx/NumSim runtime (or diagnostics Docker image), not CI.
"""
import os
from pathlib import Path
import py_compile
import sys
import tempfile
import unittest
from unittest.mock import patch
import numpy as np
from factory_contract import load_kernel
from checker_compat import CheckerUnsupportedError, normalize_for_checks
from harness_check import diagnostic, check
from tirx_harness.numsim.transpiler.frontend import analyze

from test_rc0 import SOURCE, TASK_SOURCE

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
        self.path.write_text(TASK_SOURCE.replace('T.cuda.cta_sync()', 'T.tvm_storage_sync("shared")'))
        result = check(self.path, 'synccheck')
        self.assertEqual(result['failure_kind'], 'trace_error')
        self.assertIn('tvm_storage_sync', result['error'])

    def test_shared_ptx_table_keeps_names_and_candidates(self):
        from tvm_tirx.backend.cuda.ptx import engine
        from tvm_tirx.backend.cuda.ptx.table import TABLE
        from checker_compat import share_ptx_table
        share_ptx_table()
        share_ptx_table()
        default = engine.PTXNamespace()
        # A namespace of an explicit table still takes the original path.
        original = engine.PTXNamespace(TABLE)
        self.assertEqual(default._by_family, original._by_family)
        self.assertIs(default._table, TABLE)
        self.assertEqual(dir(default), dir(original))
        self.assertIsNot(default._by_family, original._by_family)

    def test_unsafe_vectorized_forms_remain_unsupported(self):
        for statement in ('s[t*2] = A[t//8,t%8]',
                          's[t*2+j] = s[t*2+j+1]',
                          'T.cuda.cta_sync()'):
            with self.subTest(statement=statement):
                source = SOURCE.replace('s[t*2+j] = A[(t*2+j)//8,(t*2+j)%8]', statement)
                with self.assertRaises(CheckerUnsupportedError):
                    normalize_for_checks(self.load(source))

    def test_the_carveout_hint_changes_neither_the_gpu_ir_nor_a_verdict(self):
        import tirx_harness
        def kernel(launch, index='tid'):
            self.path.write_text(f'''import tirx_kernels.tirx_lite as txl


@txl.kernel()
def k(S: txl.Tensor((128,), "float32"), D: txl.Tensor((128,), "float32")):
    txl.device_entry(launch=txl.cuda.LaunchConfig(grid=1, block=128{launch}))
    tid = txl.thread_id()
    y = txl.local_scalar("float32")
    txl.ptx.ld.global_.f32(y, S.ptr_to([tid]))
    txl.ptx.st.global_.f32(D.ptr_to([{index}]), y)
''')
            return load_kernel(self.path, entry='k', parameters=('S', 'D'))
        def verdict(func):
            return tirx_harness.racecheck(func, {n: np.arange(128, dtype='float32') for n in 'SD'}).to_dict()['verdict']
        hint = ', preferred_shared_memory_carveout=100'
        original = kernel(hint)
        text = original.script()
        normalized, meta = normalize_for_checks(original)
        self.assertEqual(original.script(), text)
        self.assertEqual(meta['launch_hints_dropped'], ['preferred_shared_memory_carveout'])
        self.assertTrue(analyze(original).unsupported)
        self.assertEqual(analyze(normalized).unsupported, ())
        plain, meta = normalize_for_checks(kernel(''))
        self.assertNotIn('launch_hints_dropped', meta)
        self.assertEqual(normalized.script(), plain.script())
        self.assertEqual(verdict(normalized), 'clean')
        self.assertEqual(verdict(normalize_for_checks(kernel(hint, '0'))[0]), 'error')  # a race stays one
        self.assertTrue(analyze(normalize_for_checks(kernel(', cooperative=1'))[0]).unsupported)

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
        source=TASK_SOURCE.replace('s[t*2+j] =', 's[t*2+j+64] =')
        self.path.write_text(source)
        self.assertEqual(check(self.path,'racecheck')['failure_kind'],'checker_findings')
        # A guarded unreachable store must not be diagnosed as a real access.
        source=TASK_SOURCE.replace('        s[t*2+j] =', '        if t < 0:\n            s[t*2+j+64] =')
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

    def test_tvm_compile_failure_of_a_blocked_check_is_a_compile_error(self):
        from cpu_gate import preflight
        for blocked in ('checker_unsupported', 'checker_execution'):
            for error, compiler, expected in [
                    ('Check failed: reinterpret expects source and target to have the same number of bits', 'tvm',
                     'compile_error'),
                    # NVRTC on the generated source, as the GPU load compiles it: a source diagnosis is the
                    # kernel's. The three rollout kernels the dump's nvcc rejected (attention 0bec82b9,
                    # gemm_mlp 56887e1d, silu_and_mul b9b0e74b) fail NVRTC with these.
                    ('NVRTC compilation failed:\ntvm_kernels.cu(766): error: identifier "v_ptr_2" is undefined\n'
                     '100 errors detected in the compilation of "tvm_kernels.cu".', 'tvm', 'compile_error'),
                    ('NVRTC compilation failed:\ntvm_kernels.cu(405): error: identifier "v_8" is undefined', 'tvm',
                     'compile_error'),
                    ('NVRTC compilation failed:\ntvm_kernels.cu(823): error: expression must have integral or '
                     'unscoped enum type', 'tvm', 'compile_error'),
                    # A failure naming the build environment is never the kernel's.
                    ('Cannot find CUDA headers in /usr/local/cuda. Searched in: [].', 'tvm', blocked),
                    ('Failed to compile CUDA with NVRTC because the `cuda-bindings` package is not available.',
                     'tvm', blocked),
                    ('NVRTC compilation failed:\ntvm_kernels.cu(3): catastrophic error: cannot open source file '
                     '"cuda_fp8.h"', 'tvm', blocked),
                    ('NVRTC compilation failed: nvrtcResult.NVRTC_ERROR_OUT_OF_MEMORY', 'tvm', blocked),
                    # NVRTC/nvcc (dump_module) or tool failures are not TVM's own diagnosis.
                    ('nvcc -ptx failed (arch=sm_100a)', None, blocked),
                    (None, None, blocked)]:
                def result(path, tool):
                    if tool == 'dump':
                        out = dict(source_sha256='same', status='failed' if error else 'passed',
                                   failure_kind='compile_error' if error else None, error=error, traceback='')
                        return {**out, 'compiler': compiler} if compiler else out
                    return dict(tool=tool, source_sha256='same', status='failed', failure_kind=blocked,
                                report={'verdict': 'incomplete'})
                with self.subTest(blocked=blocked, error=error), patch('cpu_gate.check', side_effect=result):
                    for item in preflight('file').values():
                        self.assertEqual(item['failure_kind'], expected)
                        self.assertEqual(item['compile_diagnostic'].get('compiler'), compiler)

    def test_nvrtc_failure_at_gpu_load_is_a_compile_error(self):
        # tvm.compile in this CPU sandbox keeps the CUDA source uncompiled; the GPU load compiles it
        # with NVRTC. A codegen post-processing hook appends a device function NVRTC rejects (as the
        # three rollout kernels' sources were), which tvm.compile itself accepts.
        import tvm_ffi
        from cpu_gate import preflight
        from harness_check import compile_check
        broken = '\n__device__ int numsim_gate_probe() { return no_such_identifier; }\n'
        tvm_ffi.register_global_func('tvm_callback_cuda_postproc', lambda code, target: code + broken, override=True)
        try:
            self.path.write_text(TASK_SOURCE)
            result = compile_check(self.path)
            self.assertEqual((result['failure_kind'], result.get('compiler')), ('compile_error', 'tvm'), result)
            head = result['error'].split('\n\n')[0]
            self.assertIn('NVRTC compilation failed', head)
            self.assertIn('identifier "no_such_identifier" is undefined', head)
            # The checks of this kernel are clean: no compile diagnosis is run, as before.
            self.assertEqual({c['failure_kind'] for c in preflight(self.path).values()}, {None})
        finally:
            tvm_ffi.register_global_func('tvm_callback_cuda_postproc', lambda code, target: code, override=True)
        # The same kernel without the appended function builds.
        self.assertIsNone(compile_check(self.path)['failure_kind'])

    def test_compile_check_is_load_and_tvm_compile_only(self):
        from harness_check import compile_check
        self.path.write_text(SOURCE)
        self.assertEqual(compile_check(self.path)['failure_kind'], None)
        # A trace failure is not a TVM compile diagnosis.
        self.path.write_text(SOURCE.replace('T.cuda.cta_sync()', 'T.cuda.no_such_sync()'))
        result = compile_check(self.path)
        self.assertEqual(result['failure_kind'], 'trace_error')
        self.assertNotIn('compiler', result)

    def test_integer_select_condition_is_a_compile_error_not_a_crash(self):
        # TVM's lowering rejects a value select on an int32 condition (its simplifier negates it with
        # the boolean-only Not); the same select aborted the gate inside the CTA reduction's walk.
        from cpu_gate import preflight
        from checker_compat import CtaRefuse, reduced_function
        line = '        C[(t*2+j)//8,(t*2+j)%8] = s[((t+16)%32)*2+j]'
        assert line in TASK_SOURCE
        for condition, expected in (('t & 1', 'compile_error'), ('(t & 1) == 1', None)):
            with self.subTest(condition=condition):
                self.path.write_text(TASK_SOURCE.replace(line, line.replace(
                    's[((t+16)%32)*2+j]', f'T.if_then_else({condition}, s[((t+16)%32)*2+j], s[((t+17)%32)*2+j])')))
                checks = preflight(self.path)
                self.assertEqual({c['failure_kind'] for c in checks.values()}, {expected}, checks)
                if expected:
                    # TVM either raises its type check or aborts on it (std::terminate in a noexcept
                    # visitor); both are the kernel's compile error, never a crashed gate.
                    self.assertRegex(checks['synccheck']['error'], r'Check failed|\(tvm\.compile\) crashed')
                    func, _ = normalize_for_checks(load_kernel(self.path))
                    with self.assertRaisesRegex(CtaRefuse, 'not boolean'):
                        reduced_function(func, [2, 1, 1], [0, 1])

    def test_shared_memory_past_the_b200_limit_is_an_invalid_launch(self):
        # The checkers analyze the kernel for sm_100a, the GPU evaluation's target: 227 KiB of shared
        # memory per block. 300 KiB is a launch CUDA rejects; 200 KiB is checked as before.
        line = '    s = T.alloc_shared((64,), "bfloat16")'
        assert line in TASK_SOURCE
        for words, expected in ((76800, 'checker_findings'), (51200, None)):
            with self.subTest(words=words):
                self.path.write_text(TASK_SOURCE.replace(line, line + f'''
    big = T.alloc_shared(({words},), "float32")
    big[t] = T.float32(1)''').replace('    T.cuda.cta_sync()\n', '    T.cuda.cta_sync()\n    s[t] = T.Cast("bfloat16", big[(t + 1) % 32])\n    T.cuda.cta_sync()\n', 1))
                for tool in ('synccheck', 'racecheck'):
                    result = check(self.path, tool)
                    self.assertEqual(result['failure_kind'], expected, result)
                    if expected:
                        self.assertEqual([f['kind'] for f in result['report']['findings']], ['invalid_launch'])
                        self.assertIn('sm_100a', result['report']['findings'][0]['message'])

    def test_alignment_requires_source_linked_native_fault(self):
        text='warp 0 failed: kernel:0/warp:0/seq:4/source:op:98/loops:[] kind:load active_mask:0xffffffff: load requires 4-byte alignment on lane 1'
        for op,msg,expected in [('tirx.ptx.ld_vec',text,'checker_findings'),
                                ('',text,'checker_execution'),('tirx.ptx.ld_vec','engine timed out','checker_execution')]:
            finding={'kind':'engine_error','message':msg,'details':{'operation':{'source':{'op_name':op}}}}
            r=diagnostic({'tool':'racecheck','report':{'verdict':'error','findings':[finding]}})
            self.assertEqual(r['failure_kind'],expected)

    def test_misaligned_vector_store_is_a_finding(self):
        # The engine names st.v2/v4 "vector store" (io.rs raw_store_vector_physical_ptr_warp).
        prefix = 'warp 0 failed: kernel:0/warp:0/seq:4/source:op:98/loops:[] kind:%s active_mask:0xffffffff: '
        for kind, op, msg, expected in [
                ('store', 'tirx.ptx.st_vec', 'vector store requires 16-byte alignment on lane 1', 'checker_findings'),
                ('load', 'tirx.ptx.st_vec', 'vector store requires 16-byte alignment on lane 1', 'checker_execution'),
                ('store', 'tirx.ptx.st_vec', 'vector store requires at least one value', 'checker_execution'),
                ('store', 'tirx.ptx.st_vec', 'cp.async source requires 16-byte alignment on lane 1', 'checker_execution')]:
            finding = {'kind': 'engine_error', 'message': prefix % kind + msg,
                       'details': {'operation': {'source': {'op_name': op}}}}
            r = diagnostic({'tool': 'racecheck', 'report': {'verdict': 'error', 'findings': [finding]}})
            self.assertEqual(r['failure_kind'], expected, msg)
        for col, expected in ((2, 'checker_findings'), (8, None)):  # 4 bytes into a row; 16 bytes
            self.path.write_text(self.VECTOR_STORE.replace('COL', str(col)))
            for mode in ('synccheck', 'racecheck'):
                with self.subTest(col=col, mode=mode):
                    r = check(self.path, mode)
                    self.assertEqual(r['failure_kind'], expected, r.get('report', {}).get('findings'))

    # A 16-byte load and store; COL is the store's column.
    VECTOR_STORE = """import tirx_kernels.tirx_lite as txl
@txl.kernel()
def gemm(A: txl.Tensor((128,128),'bfloat16'), B: txl.Tensor((128,128),'bfloat16'), C: txl.Tensor((128,128),'bfloat16')):
    txl.device_entry(launch=txl.cuda.LaunchConfig(grid=1,block=32))
    t = txl.cast(txl.thread_id(), 'int64')
    w = txl.alloc_local([4], 'uint32')
    txl.ptx.ld.global_.nc.v4.b32(w[0], w[1], w[2], w[3], A.ptr_to([t, txl.int64(0)]))
    txl.ptx.st.global_.v4.b32(C.ptr_to([t, txl.int64(COL)]), w[0], w[1], w[2], w[3])
"""

    def test_rewritten_kernel_is_checked_not_its_old_bytecode(self):
        # Two kernels of one length written within one second: Python takes the first one's cached bytecode
        # for the second's. It reported the aligned store as misaligned, and the misaligned one as clean.
        for first, second in ((2, 8), (8, 2)):
            for mode in ('synccheck', 'racecheck'):
                with self.subTest(first=first, second=second, mode=mode), \
                        patch.object(sys, 'dont_write_bytecode', False):
                    for col in (first, second):
                        self.path.write_text(self.VECTOR_STORE.replace('COL', str(col)))
                        os.utime(self.path, (1_000_000_000, 1_000_000_000))
                        # What python -m py_compile or an import of the kernel leaves behind.
                        if col == first:
                            py_compile.compile(str(self.path), doraise=True)
                        r = check(self.path, mode)
                        self.assertEqual(r['failure_kind'], 'checker_findings' if col == 2 else None,
                                         r.get('report', {}).get('findings'))

    def test_alignment_verdict_ignores_the_host_address(self):
        # The engine tests an access's offset in its buffer, not NumPy's address: no placement of the inputs
        # refuses an aligned store or passes a misaligned one.
        import tirx_harness

        def placed(residue):
            raw = np.zeros(128 * 128 * 2 + 256, dtype='uint8')
            start = (residue - raw.ctypes.data) % 256
            array = raw[start:start + 128 * 128 * 2].view('uint16').reshape(128, 128)
            self.assertEqual(array.ctypes.data % 256, residue)
            return array
        for col, expected in ((2, 'error'), (4, 'error'), (8, 'clean')):
            func, _ = normalize_for_checks(self.load(self.VECTOR_STORE.replace('COL', str(col))))
            for residue in (0, 2, 4, 8, 12, 16):
                for mode in ('synccheck', 'racecheck'):
                    with self.subTest(col=col, residue=residue, mode=mode):
                        report = getattr(tirx_harness, mode)(func, {name: placed(residue) for name in 'ABC'}).to_dict()
                        self.assertEqual(report['verdict'], expected, report['findings'])

    def test_refolding_requires_equal_expansion_and_preserves_race(self):
        from checker_compat import checked_loop_form
        from test_cta_classes import full_report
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
        report=full_report('racecheck',compact,inputs)
        self.assertTrue(any(x['kind']=='data_race' for x in report['findings']),report['verdict'])

    # The shape of a model kernel that ran the CPU gate past its 600 s budget: helper functions,
    # three literal Python range loops and a let-bound thread_id. Unrolled at trace time, it gave
    # NumSim 8192 straight-line iterations.
    HELPER_GEMM = """import tirx_kernels.tirx_lite as txl


def _load_bf16_f32(ptr):
    word = txl.local_scalar("uint16")
    txl.ptx.ld.global_.nc.b16(word, ptr)
    return txl.reinterpret(txl.cast(word, "uint32") << txl.uint32(16), ty="float32")


def _store_bf16(ptr, value):
    word = txl.local_scalar("uint16")
    txl.ptx.cvt.rn.bf16.f32(word, value)
    txl.ptx.st.global_.b16(ptr, word)


@txl.kernel()
def gemm(
    A: txl.Tensor((128, 128), "bfloat16"),
    B: txl.Tensor((128, 128), "bfloat16"),
    C: txl.Tensor((128, 128), "bfloat16"),
):
    txl.device_entry(launch=txl.cuda.LaunchConfig(grid=1, block=256))
    tid = txl.thread_id()
    x = txl.cast(tid % txl.uint32(32), "int64")
    y = txl.cast(tid // txl.uint32(32), "int64")
    for s in range(S):
        r = x + txl.int64(32 * s)
        for t in range(T):
            c = y * txl.int64(16) + txl.int64(t)
            acc = txl.local_scalar("float32", init=txl.float32(0.0))
            for k in range(K):
                a = _load_bf16_f32(A.ptr_to([r, txl.int64(k)]))
                b = _load_bf16_f32(B.ptr_to([c, txl.int64(k)]))
                txl.ptx["fma.rn.f32"](acc, a, b, acc)
            _store_bf16(C.ptr_to([r, c]), acc)
"""

    def helper_gemm(self, s, t, k, race=False):
        source = self.HELPER_GEMM.replace('range(S)', f'range({s})').replace(
            'range(T)', f'range({t})').replace('range(K)', f'range({k})')
        if race:
            # Every warp's threads store to the same column: a cross-warp write race.
            source = source.replace('C.ptr_to([r, c])', 'C.ptr_to([r, txl.int64(0)])')
        return source

    def rolled(self, source):
        from checker_compat import checked_loop_form
        f = self.load(source)
        compact, count = checked_loop_form(self.path, source, f, entry='gemm', parameters=('A', 'B', 'C'))
        return f, compact, count

    def verdicts(self, func):
        from test_cta_classes import full_report
        inputs = {str(p.name): np.zeros((128, 128), dtype='uint16') for p in func.params}
        return {mode: full_report(mode, func, inputs) for mode in ('synccheck', 'racecheck')}

    def test_refolding_covers_helpers_and_let_bound_thread_id(self):
        # 4 x 16 x 64 = 4096 unrolled iterations: rolled into the three loops, checked quickly and clean.
        _, compact, count = self.rolled(self.helper_gemm(4, 16, 64))
        self.assertEqual(count, 3)
        self.assertEqual({mode: r['verdict'] for mode, r in self.verdicts(compact).items()},
                         {'synccheck': 'clean', 'racecheck': 'clean'})

    def test_refolded_verdicts_match_unrolled(self):
        # Small enough to check unrolled too; only the size threshold is lowered.
        with patch('checker_compat.ROLL_MIN_ITERATIONS', 1):
            for race in (False, True):
                with self.subTest(race=race):
                    original, compact, count = self.rolled(self.helper_gemm(2, 2, 4, race=race))
                    self.assertEqual(count, 3)
                    unrolled, refolded = self.verdicts(original), self.verdicts(compact)
                    self.assertEqual({m: r['verdict'] for m, r in refolded.items()},
                                     {m: r['verdict'] for m, r in unrolled.items()})
                    self.assertEqual(refolded['racecheck']['verdict'], 'error' if race else 'clean')
                    for report in (unrolled, refolded):
                        self.assertEqual(any(x['kind'] == 'data_race' for x in report['racecheck']['findings']),
                                         race)

    def test_unproven_refolding_falls_back_to_the_original(self):
        with patch('checker_compat.ROLL_MIN_ITERATIONS', 1):
            source = self.helper_gemm(2, 2, 4)
            # The rolled proposal traces to a different kernel: the expansion proof fails.
            f = self.load(source)
            with patch('factory_contract.load_kernel', return_value=self.load(SOURCE)):
                from checker_compat import checked_loop_form
                original, count = checked_loop_form(self.path, source, f, entry='gemm', parameters=('A', 'B', 'C'))
            self.assertEqual(count, 0)
            self.assertTrue(original.same_as(f))
            # A loop variable used as a Python value cannot be traced symbolically: no proposal.
            indexed = source.replace('txl.int64(32 * s)', 'txl.int64((0, 64)[s])')
            f, original, count = self.rolled(indexed)
            self.assertEqual(count, 0)
            self.assertTrue(original.same_as(f))
            # A second definition of the entry name is not rolled.
            twice = source + '\n\ngemm = gemm\n\n\ndef gemm():\n    pass\n'
            from checker_compat import checked_loop_form
            self.assertEqual(checked_loop_form(self.path, twice, f, entry='gemm', parameters=('A', 'B', 'C'))[1], 0)

    def test_status_distinguishes_missing_coverage(self):
        for verdict, kind in (('incomplete','checker_unsupported'),('review',None),('clean',None)):
            self.assertEqual(diagnostic({'tool':'racecheck','report':{'verdict':verdict}})['failure_kind'], kind)
        self.assertEqual(diagnostic({'tool':'numsim','report':{'ok':False}})['failure_kind'], 'numerical_mismatch')

if __name__ == '__main__':
    unittest.main()
