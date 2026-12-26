"""load_check.py: a kernel that does not load fails before the CPU gate waits for free CPUs, with the gate's own result."""
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import AsyncMock, patch

from . import enroot_worker, task_registry
from .checked_evaluator import CheckedEvaluator
from .environment import SandboxInfrastructureError

BASE = Path(__file__).resolve().parents[2] / 'setup/tirx-b200'
# The shape of harness_check.check: the source rule, the load, its last step, then the checks.
HARNESS = '''
import hashlib, os, signal
from pathlib import Path
def bound_result(item, budget): return item
def compile_check(path): raise AssertionError('not reached')
def crash_cause(path): raise AssertionError('not reached')
ENVIRONMENT_ERRORS = None
PLACE = None
def keep_place(): pass
def say_place_before(limit, say): return lambda: None
def refuse_uncompilable(func, path, source): pass
def failure(identity, stage, exc, message=None, source=''):
    return {**identity, 'status': 'failed', 'stage': stage, 'failure_kind': stage, 'error': message or str(exc)}
def check(path, mode):
    source = Path(path).read_text()
    identity = {'source_sha256': hashlib.sha256(source.encode()).hexdigest(), 'tool': mode}
    stage = 'source_contract'
    try:
        if source.startswith('import os'):
            raise ValueError('rule')
        stage = 'trace_error'
        exec(compile(source, str(path), 'exec'), {'os': os, 'signal': signal, 'path': path})
        refuse_uncompilable(None, path, source)
        stage = 'checker_execution'
        raise RuntimeError('the checks ran')
    except Exception as error:
        return failure(identity, stage, error, f'{path}: {error}', source)
'''


class ScriptTests(unittest.TestCase):
    def answer(self, source, harness=HARNESS):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / 'harness_check.py').write_text(harness)
            shutil.copy(BASE / 'cpu_gate.py', root)
            shutil.copy(BASE / 'load_check.py', root)
            done = subprocess.run([sys.executable, str(root / 'load_check.py')], input=source, text=True,
                                  capture_output=True, timeout=60, cwd='/')
            gate = None
            if done.returncode == 0 and done.stdout != '{}\n':
                gate = subprocess.run([sys.executable, '-c', f'import sys, json; sys.path[0] = {directory!r}; import cpu_gate; '
                                       f'from pathlib import Path; cpu_gate.main(Path({directory!r}) / "kernel.py")'], input=source,
                                      text=True, capture_output=True, timeout=60).stdout.replace(directory, '/workspace')
        return done, gate

    def test_a_load_failure_is_the_gates_result_byte_for_byte(self):
        for source, kind in (('import os\n', 'source_contract'), ('x = 1 / 0\n', 'trace_error'),
                             ('print("noise")\nregs = [1]\nregs[4]\n', 'trace_error')):
            done, gate = self.answer(source)
            self.assertEqual((done.returncode, done.stderr, done.stdout), (0, '', gate))
            race = json.loads(done.stdout)['racecheck']
            self.assertEqual((race['failure_kind'], race['source_sha256']), (kind, hashlib.sha256(source.encode()).hexdigest()))
            self.assertTrue(race['error'].startswith('/workspace/kernel.py: '))

    def test_everything_else_is_left_to_the_gate(self):
        for source in ('x = 1\n', 'raise MemoryError()\n', 'open("/no/such/file")\n', 'os.kill(os.getpid(), signal.SIGABRT)\n'):
            done, _ = self.answer(source)
            self.assertEqual((done.returncode, done.stdout), (0, '{}\n'), source + done.stderr)
        done, _ = self.answer('x = 1 / 0\n', HARNESS.replace('refuse_uncompilable', 'renamed'))
        self.assertNotEqual(done.returncode, 0)

    def test_the_last_step_of_the_load_is_where_it_stops(self):
        text = (BASE / 'harness_check.py').read_text()
        body = text[text.index('def check_registry_task('):text.index("TARGET_ARCH = 'sm_100a'")]
        steps = [body.index(step) for step in ("stage = 'source_contract'", 'validate(source', "stage = 'trace_error'",
                                               'bounded_load(', 'check_expression_size(func)', 'refuse_uncompilable(func, path, source)',
                                               'settle(mode, func', 'except Exception as exc:', 'failure(identity, stage, exc')]
        self.assertEqual(steps, sorted(steps))
        self.assertIn("\ndef failure(identity, stage, exc, message=None, source=''):\n", text)  # HARNESS calls it like this


class EvaluatorTests(unittest.IsolatedAsyncioTestCase):
    async def evaluate(self, answer, source='x'):
        """(report, gate runs, timing) with the episode sandbox's answer; the gate itself finds a data race."""
        digest = hashlib.sha256(source.encode()).hexdigest()
        gate = {'racecheck': {'source_sha256': digest, 'tool': 'racecheck', 'status': 'failed', 'stage': 'racecheck',
                              'failure_kind': 'checker_findings', 'report': {'verdict': 'error', 'findings': []}}}
        with tempfile.TemporaryDirectory() as directory:
            evaluator = CheckedEvaluator(Path(directory), 'img', 'http://unused')
            evaluator.gpu = AsyncMock()
            evaluator.load_check = answer and AsyncMock(return_value=answer(digest))
            with patch('examples.tirx_agent.checked_evaluator.subprocess.run',
                       return_value=subprocess.CompletedProcess([], 0, json.dumps(gate), '')) as run:
                report = await evaluator(source, {})
            evaluator.gpu.assert_not_awaited()
            return report, run.call_count, json.loads((Path(directory) / 'preflight-001.timing.json').read_text())

    @staticmethod
    def failed(digest, kind='trace_error'):
        return json.dumps({'racecheck': {'source_sha256': digest, 'tool': 'racecheck', 'status': 'failed', 'stage': kind,
                                         'failure_kind': kind, 'error': 'line 3: no'}})

    async def test_a_load_failure_needs_no_gate_and_reads_as_the_gates(self):
        report, gates, timing = await self.evaluate(self.failed)
        self.assertEqual((gates, timing['load_check']), (0, True))
        self.assertEqual((report['failure_kind'], report['stage'], report['evaluated_by'], report['correct']),
                         ('trace_error', 'trace_error', 'cpu_gate', False))
        self.assertEqual(report['cpu_checks']['racecheck']['error'], 'line 3: no')
        self.assertEqual(report['cpu_gate_time']['limit_seconds'], 600)

    async def test_any_other_answer_goes_to_the_gate(self):
        for answer in (None, lambda digest: None, lambda digest: '{}', lambda digest: 'x', lambda digest: '[1]',
                       lambda digest: self.failed('another source'), lambda digest: self.failed(digest, 'checker_findings')):
            report, gates, timing = await self.evaluate(answer)
            self.assertEqual((report['failure_kind'], gates, 'load_check' in timing), ('checker_findings', 1, False))


class SandboxTests(unittest.IsolatedAsyncioTestCase):
    async def test_a_failed_request_is_no_answer(self):
        from .enroot_environment import EnrootEnvironment
        env = EnrootEnvironment.__new__(EnrootEnvironment)
        ended = {'exit_code': 0, 'timed_out': False, 'truncated': False, 'stdout': b'{}\n'}
        for result, answer in ((ended, '{}\n'), ({**ended, 'exit_code': 1}, None), ({**ended, 'timed_out': True}, None),
                               ({**ended, 'truncated': True}, None)):
            env.request = AsyncMock(return_value=result)
            self.assertEqual(await env.load_check('source'), answer)
        env.request.assert_awaited_with('load_check', source='source')
        env.request = AsyncMock(side_effect=SandboxInfrastructureError('gone'))
        self.assertIsNone(await env.load_check('source'))

    def test_its_limits(self):
        self.assertEqual(enroot_worker.REQUEST_SECONDS, {'artifact': 60, 'load_check': 90})
        self.assertEqual(enroot_worker.cpu_time_limit('load_check', 90, 4), 90)

    def test_it_runs_the_pinned_copy_and_nothing_without_one(self):
        self.assertIn(enroot_worker.LOAD_CHECK_ARGV[-1], task_registry.gate_file_pins())
        self.assertEqual(subprocess.run(enroot_worker.NO_LOAD_CHECK_ARGV, capture_output=True).stdout, b'{}\n')
        source = Path(enroot_worker.__file__).read_text()
        self.assertIn('argv = LOAD_CHECK_ARGV if LOAD_CHECK_ARGV[-1] in spec_files else NO_LOAD_CHECK_ARGV', source)
        self.assertNotIn('load_check.py\').read', source)  # no request reads the checkout


if __name__ == '__main__':
    unittest.main()
