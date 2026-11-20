"""The trusted CPU gate caps findings before serializing; verdicts and the evaluator report keep the count."""
import hashlib
import importlib.util
import io
import json
from pathlib import Path
import sys
import tempfile
import types
import unittest
from unittest.mock import AsyncMock, patch

GATE = Path(__file__).resolve().parents[2] / 'setup/tirx-b200/cpu_gate.py'


def load_gate(check):
    stub = types.ModuleType('harness_check')
    stub.check = check
    with patch.dict(sys.modules, {'harness_check': stub}):
        spec = importlib.util.spec_from_file_location('cpu_gate_under_test', GATE)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
    return module


def flood(path, mode, count=10_000):
    source = Path(path).read_text()
    findings = [{'kind': 'data_race', 'message': f'write-write race {i} on C[{i % 64}]',
                 'details': {'index': i, 'threads': [i % 256, (i + 1) % 256]}} for i in range(count)]
    return {'source_sha256': hashlib.sha256(source.encode()).hexdigest(), 'tool': mode, 'status': 'failed',
            'stage': mode, 'failure_kind': 'checker_findings', 'next_step': 'repair',
            'report': {'verdict': 'error', 'findings': findings if mode == 'racecheck' else findings[:3],
                       'summary': {'races': count}, 'analysis_normalization': {}}}


class CpuGateFindingsCapTests(unittest.TestCase):
    def run_gate(self, check):
        gate = load_gate(check)
        with tempfile.TemporaryDirectory() as directory:
            out = io.StringIO()
            gate.main(Path(directory) / 'kernel.py', io.StringIO('kernel source'), out)
        return gate, out.getvalue()

    def test_many_findings_are_capped_in_order_with_counts(self):
        gate, output = self.run_gate(flood)
        self.assertEqual(output.count('\n'), 1)
        self.assertLess(len(output), 50_000)
        checks = json.loads(output)
        race, sync = checks['racecheck']['report'], checks['synccheck']['report']
        self.assertEqual(len(race['findings']), gate.FINDINGS_KEPT)
        self.assertEqual([f['details']['index'] for f in race['findings']], list(range(gate.FINDINGS_KEPT)))
        self.assertEqual((race['findings_total'], race['findings_truncated']), (10_000, True))
        self.assertEqual((len(sync['findings']), sync['findings_total'], sync['findings_truncated']), (3, 3, False))
        # Nothing but the findings list changes.
        reference = flood(Path(__file__), 'racecheck')
        for key in ('tool', 'status', 'stage', 'failure_kind', 'next_step'):
            self.assertEqual(checks['racecheck'][key], reference[key])
        self.assertEqual(race['verdict'], 'error')
        self.assertEqual(race['summary'], {'races': 10_000})

    def test_reports_without_findings_are_untouched(self):
        def clean(path, mode):
            return {'source_sha256': 'x', 'tool': mode, 'status': 'passed', 'report': {'verdict': 'clean'}}
        _, output = self.run_gate(clean)
        self.assertEqual(json.loads(output), {m: clean(None, m) for m in ('synccheck', 'racecheck')})


class EvaluatorKeepsFindingCountTests(unittest.IsolatedAsyncioTestCase):
    async def test_feedback_carries_total_and_truncation(self):
        from .checked_evaluator import CheckedEvaluator
        gate = load_gate(flood)
        source = 'kernel source'
        with tempfile.TemporaryDirectory() as directory:
            out = io.StringIO()
            gate.main(Path(directory) / 'kernel.py', io.StringIO(source), out)
            evaluator = CheckedEvaluator(Path(directory), 'img', 'http://unused')
            evaluator.gpu = AsyncMock()
            import subprocess
            with patch('examples.tirx_agent.checked_evaluator.subprocess.run',
                       return_value=subprocess.CompletedProcess([], 0, out.getvalue(), '')):
                report = await evaluator(source, {})
        race = report['cpu_checks']['racecheck']['report']
        self.assertEqual((race['findings_total'], race['findings_truncated'], len(race['findings'])), (10_000, True, 50))
        self.assertEqual(report['failure_kind'], 'checker_findings')
        evaluator.gpu.assert_not_called()


if __name__ == '__main__':
    unittest.main()
