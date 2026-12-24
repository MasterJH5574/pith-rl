"""The rules of measure_timer_resets.py, its variants and buffers, and that a dry run builds its twelve requests."""
import contextlib
import importlib
import io
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest import mock

from examples.tirx_agent.test_measure_l2_hints import CANDIDATE

SETUP = Path(__file__).resolve().parents[2] / 'setup/tirx-b200'
SILU = '    for sub in range(VPT):\n' + CANDIDATE
GDN = '''    idx = txl.cta_id()
        txl.ptx["ld.global.L1::evict_last.v4.f32"](s0, s1, s2, s3, S.ptr_to([n, h, t, 4 * i]))
'''


class ResetTests(unittest.TestCase):
    def setUp(self):
        with mock.patch.object(sys, 'path', [str(SETUP / 'rl'), str(SETUP), *sys.path]):
            self.script = importlib.import_module('measure_timer_resets')
            self.references = {name: importlib.import_module(f'{module}_reference').BUFFERS for name, module in
                               (('none', 'silu_mul'), ('gdn', 'gdn_decode'), ('gemm', 'gemm_mlp'), ('gemv', 'gemv_decode'))}

    def control(self, name):
        return (SETUP / f'rl/controls/{name}.py').read_text()

    def test_every_variant_has_a_source_and_the_task_s_buffers(self):
        script = self.script
        kernels = script.sources(SILU, self.control('silu_and_mul'), GDN, 'gemm', 'gemv')
        self.assertEqual(set(kernels), {name for names in script.GROUPS.values() for name in names} | {'sweeps'})
        self.assertEqual(set(kernels) - {'sweeps'}, {*script.TWINS, *script.PLAIN})
        self.assertEqual({name for name, text in kernels.items() if 'evict_last' in text}, {*script.TWINS, 'sweeps'})
        for name, buffers in self.references.items():
            self.assertEqual([spec[1:] for spec in script.buffers_of(name)], [tuple(spec[1:4]) for spec in buffers], name)
        for names in script.GROUPS.values():  # a variant and its plain twin share their requests
            self.assertTrue(all(script.TWINS.get(name, name) in names for name in names))

    def test_the_number_of_copies(self):
        l2 = 132_644_864
        self.assertEqual([self.script.copies_needed(b, l2) for b in (37_748_736, 73_400_320, 151_300_000, 1 << 30)], [8, 4, 2, 2])

    def times(self, stopping, slower):
        """The hinted kernels gain 2 us except under the modes ``stopping``; ``slower`` adds its us to every kernel."""
        script = self.script
        return {name: {mode: 8.0 + slower.get(mode, 0) - (2 if name in script.TWINS and mode not in stopping else 0)
                       for mode in ('official', *script.MODES)} for name in (*script.PLAIN, *script.TWINS)}

    def test_the_rules(self):
        judge, fresh = self.script.judge, ('fresh', 'fresh_tlb', 'fresh_read', 'fresh_touch')
        slower = {'fresh': .5, 'fresh_touch': .5, 'fresh_tlb': .05, 'fresh_read': .05, 'rot': .4}
        found = judge(self.times(fresh, slower))
        self.assertEqual((found['verdict'], found['mode'], found['fresh_shift_is_translation']), ('winner', 'fresh_tlb', True))
        self.assertEqual(judge(self.times(('first', 'rot', *fresh), slower))['mode'], 'first')
        found = judge(self.times(('rot', 'fresh', 'fresh_touch'), slower))
        self.assertEqual((found['verdict'], found['mode']), ('recalibrate', 'rot'))
        self.assertEqual(judge(self.times((*fresh, 'zero'), slower))['verdict'], 'invalid')
        self.assertEqual(judge(self.times(fresh, slower), ['gdn rot: 1'])['verdict'], 'invalid')
        self.assertEqual(judge(self.times(fresh, slower), (), ['cuda_event'])['verdict'], 'invalid')
        self.assertEqual(judge(self.times(fresh, {**slower, 'zero_again': 1}))['verdict'], 'invalid')
        times = self.times(fresh, slower)
        times['quarter']['fresh_tlb'] = 7.0  # one kernel that still keeps data is enough
        self.assertEqual(judge(times)['mode'], 'fresh_read')

    def test_a_dry_run_builds_every_request(self):
        try:
            from examples.tirx_agent import gpu_run
            from kcoral.client import Program
            Program.upload
        except (ImportError, AttributeError) as error:
            self.skipTest(str(error))
        with tempfile.TemporaryDirectory() as directory, contextlib.redirect_stdout(io.StringIO()) as printed, \
                mock.patch.object(gpu_run.GpuRunner, 'execute', side_effect=RuntimeError('closed port')), \
                mock.patch.dict(os.environ, {'TIRX_KCORAL_URL': 'http://127.0.0.1:1'}):
            silu, gdn = Path(directory, 'silu.py'), Path(directory, 'gdn.py')
            silu.write_text('import tirx_kernels.tirx_lite as txl\n' + SILU)
            gdn.write_text('import tirx_kernels.tirx_lite as txl\n' + GDN)
            code = self.script.main(['--dry', directory, str(silu), str(gdn)])
        self.assertEqual(code, 0, printed.getvalue())
        self.assertIn('"built": 12', printed.getvalue())


if __name__ == '__main__':
    unittest.main()
