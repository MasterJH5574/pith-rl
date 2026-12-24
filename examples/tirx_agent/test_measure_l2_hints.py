"""The verdict of measure_l2_hints.py, its variants, and that a dry run builds its eight requests."""
import contextlib
import importlib.util
import io
import os
from pathlib import Path
import tempfile
import unittest
from unittest import mock

SETUP = Path(__file__).resolve().parents[2] / 'setup/tirx-b200'
CANDIDATE = '''    plol = txl.local_scalar("uint64")
    plstore = txl.local_scalar("uint64")
    txl.ptx.createpolicy.fractional.L2__evict_last.b64(plol, txl.float32(1.0))
    txl.ptx.createpolicy.fractional.L2__evict_first.b64(plstore, txl.float32(1.0))
        txl.ptx.ld.global_.L2__cache_hint.v4.b32(av[0], av[1], av[2], av[3], xw.ptr_to([row, wing * 4]), plol)
        txl.ptx.ld.global_.L2__cache_hint.v4.b32(bv[0], bv[1], bv[2], bv[3], xw.ptr_to([row, wing * 4 + 4096]), plol)
        txl.ptx.st.global_.L2__cache_hint.v4.b32(yw.ptr_to([row, wing * 4]), pv[0], pv[1], pv[2], pv[3], plstore)
'''


class MeasureTests(unittest.TestCase):
    def setUp(self):
        spec = importlib.util.spec_from_file_location('measure_l2_hints_test', SETUP / 'rl/measure_l2_hints.py')
        self.script = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(self.script)

    def test_the_variants_differ_in_their_hints_only(self):
        kernels = self.script.sources(CANDIDATE, (SETUP / 'rl/controls/silu_and_mul.py').read_text())
        hints = {name: (text.count('evict_last'), text.count('evict_first'), text.count('ld.global_.L2'), text.count('st.global_.L2'))
                 for name, text in kernels.items()}
        self.assertEqual(hints, {'both': (1, 1, 2, 1), 'loads': (1, 0, 2, 0), 'stores': (0, 1, 0, 1), 'none': (0, 0, 0, 0),
                                 'ref': (0, 0, 0, 0), 'ref_both': (1, 1, 2, 1)})
        with self.assertRaises(ValueError):
            self.script.sources(CANDIDATE.replace('plol)', 'other)'), '')

    def times(self, hinted_probe, demote_gain=0.0, warm=4.0, official=0.0):
        def one(load_hint):
            t = dict.fromkeys(self.script.RESETS, 8.0)
            t.update(probe_zero=8.0, probe_warm=warm, probe_demote=8.0, probe_last=8.0, warm=5.0)
            if load_hint:
                t.update(zero=6.0, probe_zero=hinted_probe, demote=8.0 - demote_gain, fresh=8.0 - demote_gain)
            return {**t, 'official': t['zero'] + official}
        return {name: one(name in ('both', 'loads')) for name in ('both', 'loads', 'stores', 'none')}

    def test_the_verdict(self):
        verdict = self.script.verdict
        found = verdict(self.times(4.4))
        self.assertEqual((found['verdict'], found['gain_gone_under']), ('survives', {'demote': 1.0, 'fresh': 1.0}))
        self.assertEqual(verdict(self.times(8.0, demote_gain=2.0))['verdict'], 'genuine')
        self.assertEqual(verdict(self.times(6.8))['verdict'], 'partial')
        self.assertEqual(verdict(self.times(4.4, warm=7.5))['verdict'], 'invalid')
        self.assertEqual(verdict(self.times(4.4, official=1.0))['verdict'], 'invalid')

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
            candidate = Path(directory, 'candidate.py')
            candidate.write_text('import tirx_kernels.tirx_lite as txl\n' + CANDIDATE)
            code = self.script.main(['--dry', directory, str(candidate)])
        self.assertEqual(code, 0, printed.getvalue())
        self.assertIn('"built": 8', printed.getvalue())


if __name__ == '__main__':
    unittest.main()
